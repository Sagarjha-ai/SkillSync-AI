"""
Security Module for Data Ingestion

Handles security sanitization, input validation, and threat detection
for resumes and job descriptions to prevent malicious content injection.
"""

import re
import html
import hashlib
import base64
from typing import Dict, List, Optional, Set, Tuple, Any
from dataclasses import dataclass
from pathlib import Path
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

@dataclass
class SecurityThreat:
    """Data class for detected security threats"""
    threat_type: str
    severity: str  # 'low', 'medium', 'high', 'critical'
    description: str
    location: str  # file path or content location
    pattern_matched: str
    confidence: float  # 0.0 to 1.0
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

@dataclass
class SecurityReport:
    """Data class for security analysis report"""
    file_path: str
    is_safe: bool
    threats: List[SecurityThreat]
    sanitization_applied: List[str]
    risk_score: float  # 0.0 to 10.0
    processing_time: float
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

class SecuritySanitizer:
    """
    Comprehensive security sanitizer for document ingestion.
    
    Features:
    - Malicious content detection
    - Input sanitization
    - XSS prevention
    - SQL injection detection
    - Binary threat detection
    - Content-based threat analysis
    - Risk scoring
    """
    
    # Malicious patterns to detect
    MALICIOUS_PATTERNS = {
        'script_injection': [
            (r'<script[^>]*>.*?</script>', 'high', 'Script tag injection'),
            (r'javascript:', 'medium', 'JavaScript protocol'),
            (r'vbscript:', 'medium', 'VBScript protocol'),
            (r'onload\s*=', 'medium', 'Event handler injection'),
            (r'onerror\s*=', 'medium', 'Error handler injection'),
            (r'onclick\s*=', 'low', 'Click handler injection'),
            (r'document\.', 'low', 'Document object access'),
            (r'window\.', 'low', 'Window object access'),
            (r'eval\s*\(', 'high', 'Eval function usage'),
            (r'Function\s*\(', 'medium', 'Function constructor'),
            (r'setTimeout\s*\(', 'low', 'Timer function'),
            (r'setInterval\s*\(', 'low', 'Interval function'),
        ],
        'sql_injection': [
            (r'(\b(SELECT|INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|EXEC|UNION)\b)', 'high', 'SQL keyword'),
            (r"('|\"|;|--|\/\*|\*\/)", 'medium', 'SQL syntax characters'),
            (r'\bOR\b.*\b1\s*=\s*1\b', 'high', 'SQL injection pattern'),
            (r'\bAND\b.*\b1\s*=\s*1\b', 'high', 'SQL injection pattern'),
            (r'\bUNION\b.*\bSELECT\b', 'high', 'SQL UNION injection'),
        ],
        'command_injection': [
            (r'[;&|`$()]', 'medium', 'Command separator'),
            (r'\b(system|exec|shell_exec|passthru|popen|proc_open)\s*\(', 'high', 'Command execution'),
            (r'\b(curl|wget|nc|netcat)\b', 'medium', 'Network command'),
            (r'\b(rm|del|format|fdisk)\b', 'high', 'Destructive command'),
            (r'\b(cat|type|more|less)\b', 'low', 'File read command'),
        ],
        'path_traversal': [
            (r'\.\./', 'high', 'Directory traversal'),
            (r'\.\\', 'high', 'Windows directory traversal'),
            (r'[/\\]*etc[/\\]passwd', 'critical', 'System file access'),
            (r'[/\\]*windows[/\\]system32', 'high', 'System directory access'),
        ],
        'binary_threats': [
            (r'\x00\x01\x02\x03\x04\x05', 'critical', 'Binary null bytes'),
            (r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', 'medium', 'Control characters'),
        ],
        'information_disclosure': [
            (r'\b(password|passwd|pwd)\s*[:=]\s*\S+', 'medium', 'Password exposure'),
            (r'\b(api[_-]?key|apikey)\s*[:=]\s*\S+', 'high', 'API key exposure'),
            (r'\b(secret|token)\s*[:=]\s*\S+', 'high', 'Secret token exposure'),
            (r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', 'low', 'Email address'),
            (r'\b\d{3}-\d{2}-\d{4}\b', 'low', 'SSN pattern'),
            (r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', 'medium', 'Credit card pattern'),
        ]
    }
    
    # Suspicious file extensions
    SUSPICIOUS_EXTENSIONS = {
        '.exe', '.bat', '.cmd', '.com', '.pif', '.scr', '.vbs', '.js', '.jar',
        '.app', '.deb', '.pkg', '.dmg', '.rpm', '.msi', '.ps1', '.sh', '.py',
        '.pl', '.rb', '.php', '.asp', '.jsp', '.dll', '.so', '.dylib'
    }
    
    # Suspicious content patterns
    SUSPICIOUS_CONTENT = [
        r'base64_decode',
        r'eval\s*\(',
        r'exec\s*\(',
        r'system\s*\(',
        r'shell_exec\s*\(',
        r'passthru\s*\(',
        r'preg_replace.*\/e',
        r'create_function\s*\(',
        r'assert\s*\(',
        r'callback\s*\(',
    ]
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize security sanitizer with configuration.
        
        Args:
            config: Configuration dictionary for security settings
        """
        self.config = config or {}
        self.enable_deep_scan = self.config.get('enable_deep_scan', True)
        self.max_file_size = self.config.get('max_file_size', 50 * 1024 * 1024)  # 50MB
        self.risk_threshold = self.config.get('risk_threshold', 7.0)  # Maximum allowed risk score
        self.enable_content_sanitization = self.config.get('enable_content_sanitization', True)
        
        # Compile regex patterns for performance
        self._compile_patterns()
        
        logger.info("SecuritySanitizer initialized")
    
    def _compile_patterns(self):
        """Compile regex patterns for better performance."""
        self.compiled_patterns = {}
        
        for threat_type, patterns in self.MALICIOUS_PATTERNS.items():
            self.compiled_patterns[threat_type] = []
            for pattern, severity, description in patterns:
                try:
                    compiled_pattern = re.compile(pattern, re.IGNORECASE | re.MULTILINE | re.DOTALL)
                    self.compiled_patterns[threat_type].append((compiled_pattern, severity, description))
                except re.error as e:
                    logger.warning(f"Failed to compile pattern '{pattern}': {e}")
    
    def scan_file(self, file_path: str) -> SecurityReport:
        """
        Scan a file for security threats.
        
        Args:
            file_path: Path to the file to scan
            
        Returns:
            SecurityReport with scan results
        """
        start_time = datetime.now().timestamp()
        file_path = Path(file_path)
        
        threats = []
        sanitization_applied = []
        
        try:
            # Check file extension
            if file_path.suffix.lower() in self.SUSPICIOUS_EXTENSIONS:
                threats.append(SecurityThreat(
                    threat_type='suspicious_extension',
                    severity='high',
                    description=f'Suspicious file extension: {file_path.suffix}',
                    location=str(file_path),
                    pattern_matched=file_path.suffix,
                    confidence=0.8
                ))
            
            # Check file size
            file_size = file_path.stat().st_size
            if file_size > self.max_file_size:
                threats.append(SecurityThreat(
                    threat_type='large_file',
                    severity='medium',
                    description=f'File size {file_size} exceeds maximum {self.max_file_size}',
                    location=str(file_path),
                    pattern_matched=f'size:{file_size}',
                    confidence=0.6
                ))
            
            # Read and scan content
            if file_size > 0:
                content = self._read_file_safely(file_path)
                if content:
                    content_threats = self._scan_content(content, str(file_path))
                    threats.extend(content_threats)
                    
                    # Apply sanitization if needed
                    if self.enable_content_sanitization and content_threats:
                        sanitized_content = self._sanitize_content(content)
                        if sanitized_content != content:
                            sanitization_applied.append('content_sanitization')
        
        except Exception as e:
            threats.append(SecurityThreat(
                threat_type='scan_error',
                severity='medium',
                description=f'Error scanning file: {str(e)}',
                location=str(file_path),
                pattern_matched='scan_error',
                confidence=0.5
            ))
        
        # Calculate risk score
        risk_score = self._calculate_risk_score(threats)
        is_safe = risk_score < self.risk_threshold
        
        processing_time = datetime.now().timestamp() - start_time
        
        return SecurityReport(
            file_path=str(file_path),
            is_safe=is_safe,
            threats=threats,
            sanitization_applied=sanitization_applied,
            risk_score=risk_score,
            processing_time=processing_time
        )
    
    def scan_text_content(self, content: str, source: str = 'unknown') -> SecurityReport:
        """
        Scan text content for security threats.
        
        Args:
            content: Text content to scan
            source: Source identifier for the content
            
        Returns:
            SecurityReport with scan results
        """
        start_time = datetime.now().timestamp()
        threats = []
        sanitization_applied = []
        
        try:
            # Scan content for threats
            content_threats = self._scan_content(content, source)
            threats.extend(content_threats)
            
            # Apply sanitization if needed
            if self.enable_content_sanitization and content_threats:
                sanitized_content = self._sanitize_content(content)
                if sanitized_content != content:
                    sanitization_applied.append('content_sanitization')
        
        except Exception as e:
            threats.append(SecurityThreat(
                threat_type='scan_error',
                severity='medium',
                description=f'Error scanning content: {str(e)}',
                location=source,
                pattern_matched='scan_error',
                confidence=0.5
            ))
        
        # Calculate risk score
        risk_score = self._calculate_risk_score(threats)
        is_safe = risk_score < self.risk_threshold
        
        processing_time = datetime.now().timestamp() - start_time
        
        return SecurityReport(
            file_path=source,
            is_safe=is_safe,
            threats=threats,
            sanitization_applied=sanitization_applied,
            risk_score=risk_score,
            processing_time=processing_time
        )
    
    def sanitize_content(self, content: str) -> Tuple[str, List[str]]:
        """
        Sanitize content by removing or neutralizing threats.
        
        Args:
            content: Content to sanitize
            
        Returns:
            Tuple of (sanitized_content, applied_sanitizations)
        """
        if not self.enable_content_sanitization:
            return content, []
        
        sanitized_content = content
        applied_sanitizations = []
        
        # HTML encoding
        if '<' in sanitized_content or '>' in sanitized_content:
            sanitized_content = html.escape(sanitized_content)
            applied_sanitizations.append('html_encoding')
        
        # Remove script tags
        if re.search(r'<script[^>]*>.*?</script>', sanitized_content, re.IGNORECASE | re.DOTALL):
            sanitized_content = re.sub(r'<script[^>]*>.*?</script>', '', sanitized_content, flags=re.IGNORECASE | re.DOTALL)
            applied_sanitizations.append('script_removal')
        
        # Remove JavaScript protocols
        if 'javascript:' in sanitized_content.lower():
            sanitized_content = re.sub(r'javascript:', '', sanitized_content, flags=re.IGNORECASE)
            applied_sanitizations.append('javascript_removal')
        
        # Remove control characters
        if re.search(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', sanitized_content):
            sanitized_content = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', sanitized_content)
            applied_sanitizations.append('control_char_removal')
        
        # Normalize whitespace
        sanitized_content = re.sub(r'\s+', ' ', sanitized_content)
        applied_sanitizations.append('whitespace_normalization')
        
        return sanitized_content.strip(), applied_sanitizations
    
    def _read_file_safely(self, file_path: Path) -> Optional[str]:
        """Safely read file content with encoding detection."""
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding, errors='strict') as f:
                        return f.read()
                except (UnicodeDecodeError, UnicodeError):
                    continue
            
            # Last resort: read with error replacement
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                return f.read()
        
        except Exception as e:
            logger.error(f"Failed to read file {file_path}: {e}")
            return None
    
    def _scan_content(self, content: str, location: str) -> List[SecurityThreat]:
        """Scan content for malicious patterns."""
        threats = []
        
        # Scan for each threat type
        for threat_type, patterns in self.compiled_patterns.items():
            for pattern, severity, description in patterns:
                try:
                    matches = pattern.finditer(content)
                    for match in matches:
                        # Calculate confidence based on context
                        confidence = self._calculate_confidence(match.group(), threat_type)
                        
                        threats.append(SecurityThreat(
                            threat_type=threat_type,
                            severity=severity,
                            description=description,
                            location=location,
                            pattern_matched=match.group(),
                            confidence=confidence
                        ))
                except Exception as e:
                    logger.warning(f"Error scanning pattern {pattern}: {e}")
        
        # Additional deep scan if enabled
        if self.enable_deep_scan:
            deep_threats = self._deep_scan_content(content, location)
            threats.extend(deep_threats)
        
        return threats
    
    def _deep_scan_content(self, content: str, location: str) -> List[SecurityThreat]:
        """Perform deep content analysis for advanced threats."""
        threats = []
        
        # Check for suspicious content patterns
        for pattern in self.SUSPICIOUS_CONTENT:
            if re.search(pattern, content, re.IGNORECASE):
                threats.append(SecurityThreat(
                    threat_type='suspicious_content',
                    severity='medium',
                    description=f'Suspicious content pattern: {pattern}',
                    location=location,
                    pattern_matched=pattern,
                    confidence=0.7
                ))
        
        # Check for encoded content
        if self._has_encoded_payload(content):
            threats.append(SecurityThreat(
                threat_type='encoded_payload',
                severity='high',
                description='Potential encoded malicious payload detected',
                location=location,
                pattern_matched='encoded_content',
                confidence=0.6
            ))
        
        # Check for excessive obfuscation
        if self._is_excessively_obfuscated(content):
            threats.append(SecurityThreat(
                threat_type='obfuscation',
                severity='medium',
                description='Excessively obfuscated content detected',
                location=location,
                pattern_matched='obfuscation',
                confidence=0.5
            ))
        
        return threats
    
    def _calculate_confidence(self, matched_text: str, threat_type: str) -> float:
        """Calculate confidence score for a detected threat."""
        base_confidence = 0.5
        
        # Adjust confidence based on threat type
        type_confidence = {
            'script_injection': 0.8,
            'sql_injection': 0.7,
            'command_injection': 0.9,
            'path_traversal': 0.8,
            'binary_threats': 0.9,
            'information_disclosure': 0.4
        }
        
        base_confidence = type_confidence.get(threat_type, 0.5)
        
        # Adjust based on complexity and context
        if len(matched_text) > 20:
            base_confidence += 0.1
        
        if any(char in matched_text for char in ['<', '>', '"', "'"]):
            base_confidence += 0.1
        
        return min(base_confidence, 1.0)
    
    def _calculate_risk_score(self, threats: List[SecurityThreat]) -> float:
        """Calculate overall risk score from detected threats."""
        if not threats:
            return 0.0
        
        severity_weights = {
            'low': 1.0,
            'medium': 3.0,
            'high': 6.0,
            'critical': 10.0
        }
        
        total_score = 0.0
        for threat in threats:
            weight = severity_weights.get(threat.severity, 1.0)
            confidence_adjusted_score = weight * threat.confidence
            total_score += confidence_adjusted_score
        
        # Normalize to 0-10 scale
        normalized_score = min(total_score, 10.0)
        
        return normalized_score
    
    def _has_encoded_payload(self, content: str) -> bool:
        """Check if content contains potentially malicious encoded payloads."""
        # Check for base64 patterns
        base64_pattern = r'[A-Za-z0-9+/]{20,}={0,2}'
        if re.search(base64_pattern, content):
            # Try to decode and check if it's suspicious
            matches = re.findall(base64_pattern, content)
            for match in matches:
                try:
                    decoded = base64.b64decode(match).decode('utf-8', errors='ignore')
                    if any(pattern in decoded.lower() for pattern in ['script', 'eval', 'exec', '<']):
                        return True
                except:
                    continue
        
        return False
    
    def _is_excessively_obfuscated(self, content: str) -> bool:
        """Check if content is excessively obfuscated."""
        # Check for high ratio of special characters
        special_chars = len(re.findall(r'[^a-zA-Z0-9\s]', content))
        total_chars = len(content)
        
        if total_chars > 0:
            special_ratio = special_chars / total_chars
            if special_ratio > 0.3:  # More than 30% special characters
                return True
        
        # Check for repetitive patterns
        if re.search(r'(.)\1{10,}', content):  # Same character repeated 10+ times
            return True
        
        return False
    
    def _sanitize_content(self, content: str) -> str:
        """Apply content sanitization."""
        sanitized, _ = self.sanitize_content(content)
        return sanitized
    
    def generate_security_report(self, reports: List[SecurityReport]) -> Dict[str, Any]:
        """
        Generate a comprehensive security report from multiple scan results.
        
        Args:
            reports: List of SecurityReport objects
            
        Returns:
            Dictionary containing comprehensive security analysis
        """
        total_files = len(reports)
        safe_files = sum(1 for r in reports if r.is_safe)
        unsafe_files = total_files - safe_files
        
        # Aggregate threats
        all_threats = []
        for report in reports:
            all_threats.extend(report.threats)
        
        # Threat statistics
        threat_types = {}
        severity_counts = {'low': 0, 'medium': 0, 'high': 0, 'critical': 0}
        
        for threat in all_threats:
            threat_types[threat.threat_type] = threat_types.get(threat.threat_type, 0) + 1
            severity_counts[threat.severity] = severity_counts.get(threat.severity, 0) + 1
        
        # Risk distribution
        risk_scores = [r.risk_score for r in reports]
        avg_risk_score = sum(risk_scores) / len(risk_scores) if risk_scores else 0
        max_risk_score = max(risk_scores) if risk_scores else 0
        
        # Processing statistics
        total_processing_time = sum(r.processing_time for r in reports)
        avg_processing_time = total_processing_time / total_files if total_files > 0 else 0
        
        return {
            'summary': {
                'total_files_scanned': total_files,
                'safe_files': safe_files,
                'unsafe_files': unsafe_files,
                'safety_rate': (safe_files / total_files * 100) if total_files > 0 else 0,
                'total_threats_detected': len(all_threats),
                'average_risk_score': round(avg_risk_score, 2),
                'maximum_risk_score': round(max_risk_score, 2),
                'total_processing_time': round(total_processing_time, 3),
                'average_processing_time': round(avg_processing_time, 3)
            },
            'threat_analysis': {
                'threat_types': threat_types,
                'severity_distribution': severity_counts,
                'high_risk_files': [r.file_path for r in reports if r.risk_score >= 7.0]
            },
            'recommendations': self._generate_recommendations(severity_counts, threat_types)
        }
    
    def _generate_recommendations(self, severity_counts: Dict[str, int], 
                                threat_types: Dict[str, int]) -> List[str]:
        """Generate security recommendations based on analysis."""
        recommendations = []
        
        if severity_counts.get('critical', 0) > 0:
            recommendations.append("CRITICAL: Immediate action required. Critical threats detected.")
        
        if severity_counts.get('high', 0) > 0:
            recommendations.append("HIGH: Review and address high-severity threats immediately.")
        
        if threat_types.get('script_injection', 0) > 0:
            recommendations.append("Implement stricter input validation to prevent script injection.")
        
        if threat_types.get('sql_injection', 0) > 0:
            recommendations.append("Use parameterized queries and input sanitization for SQL injection prevention.")
        
        if threat_types.get('command_injection', 0) > 0:
            recommendations.append("Avoid executing user input as system commands.")
        
        if threat_types.get('path_traversal', 0) > 0:
            recommendations.append("Validate and sanitize file paths to prevent directory traversal attacks.")
        
        if len(recommendations) == 0:
            recommendations.append("No significant security threats detected. Continue monitoring.")
        
        return recommendations
