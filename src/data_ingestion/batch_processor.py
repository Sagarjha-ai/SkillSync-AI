"""
Batch Processor Module for Data Ingestion

Handles batch processing of multiple resumes and job descriptions with
parallel processing, progress tracking, and error handling.
"""

import os
import time
import asyncio
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from dataclasses import dataclass, asdict
from pathlib import Path
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

from .validators import FileValidator, ValidationResult
from .resume_parser import ResumeParser, ParsedResume
from .jd_parser import JobDescriptionParser, JDSource, ParsedJobDescription
from .metadata_extractor import MetadataExtractor, DocumentMetadata, ProcessingMetadata

logger = logging.getLogger(__name__)

@dataclass
class BatchJob:
    """Data class for batch processing job"""
    job_id: str
    job_type: str  # 'resume' or 'job_description'
    files: List[str]
    sources: List[JDSource] = None
    status: str = 'pending'  # pending, running, completed, failed, cancelled
    created_at: str = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    total_files: int = 0
    processed_files: int = 0
    successful_files: int = 0
    failed_files: int = 0
    processing_time: Optional[float] = None
    errors: List[str] = None
    warnings: List[str] = None
    results: List[Any] = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()
        if self.errors is None:
            self.errors = []
        if self.warnings is None:
            self.warnings = []
        if self.results is None:
            self.results = []
        if self.sources is None:
            self.sources = []

@dataclass
class BatchProgress:
    """Data class for batch processing progress"""
    job_id: str
    total_files: int
    processed_files: int
    successful_files: int
    failed_files: int
    current_file: str
    progress_percentage: float
    estimated_time_remaining: Optional[float] = None
    processing_rate: Optional[float] = None  # files per second

class BatchProcessor:
    """
    Comprehensive batch processor for resumes and job descriptions.
    
    Features:
    - Parallel processing with configurable workers
    - Progress tracking and reporting
    - Error handling and recovery
    - Batch job management
    - Memory-efficient processing
    - Configurable processing limits
    - Real-time status updates
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize batch processor with configuration.
        
        Args:
            config: Configuration dictionary for batch processing
        """
        self.config = config or {}
        self.max_workers = self.config.get('max_workers', 4)
        self.chunk_size = self.config.get('chunk_size', 10)
        self.max_batch_size = self.config.get('max_batch_size', 100)
        self.enable_parallel = self.config.get('enable_parallel', True)
        self.progress_callback = self.config.get('progress_callback', None)
        
        # Initialize components
        self.validator = FileValidator(self.config.get('validation', {}))
        self.resume_parser = ResumeParser(self.config.get('parsing', {}))
        self.jd_parser = JobDescriptionParser(self.config.get('parsing', {}))
        self.metadata_extractor = MetadataExtractor(self.config.get('metadata', {}))
        
        # Batch job storage
        self.active_jobs: Dict[str, BatchJob] = {}
        self.job_results: Dict[str, List[Any]] = {}
        
        logger.info(f"BatchProcessor initialized with max_workers={self.max_workers}")
    
    def create_batch_job(self, files: List[str], 
                        job_type: str = 'resume',
                        job_id: Optional[str] = None,
                        jd_sources: Optional[List[JDSource]] = None) -> str:
        """
        Create a new batch processing job.
        
        Args:
            files: List of file paths to process
            job_type: Type of job ('resume' or 'job_description')
            job_id: Optional custom job ID
            jd_sources: List of JDSource objects for job descriptions
            
        Returns:
            Job ID for the created batch job
        """
        if job_id is None:
            job_id = self._generate_job_id(job_type)
        
        # Validate batch size
        if len(files) > self.max_batch_size:
            raise ValueError(f"Batch size {len(files)} exceeds maximum {self.max_batch_size}")
        
        # Create batch job
        batch_job = BatchJob(
            job_id=job_id,
            job_type=job_type,
            files=files,
            sources=jd_sources or [],
            total_files=len(files)
        )
        
        self.active_jobs[job_id] = batch_job
        logger.info(f"Created batch job {job_id} with {len(files)} files")
        
        return job_id
    
    def process_batch_job(self, job_id: str, 
                         progress_callback: Optional[Callable] = None) -> BatchJob:
        """
        Process a batch job from start to finish.
        
        Args:
            job_id: Job ID to process
            progress_callback: Optional callback for progress updates
            
        Returns:
            Completed BatchJob object
        """
        if job_id not in self.active_jobs:
            raise ValueError(f"Job {job_id} not found")
        
        batch_job = self.active_jobs[job_id]
        
        try:
            batch_job.status = 'running'
            batch_job.started_at = datetime.now().isoformat()
            
            logger.info(f"Starting batch job {job_id}")
            
            # Process files based on job type
            if batch_job.job_type == 'resume':
                results = self._process_resume_batch(batch_job, progress_callback)
            elif batch_job.job_type == 'job_description':
                results = self._process_jd_batch(batch_job, progress_callback)
            else:
                raise ValueError(f"Unsupported job type: {batch_job.job_type}")
            
            # Update job status
            batch_job.results = results
            batch_job.processed_files = len(results)
            batch_job.successful_files = sum(1 for r in results if getattr(r, 'parsing_info', {}).get('success', False))
            batch_job.failed_files = batch_job.processed_files - batch_job.successful_files
            
            # Calculate processing time
            if batch_job.started_at:
                start_time = datetime.fromisoformat(batch_job.started_at)
                end_time = datetime.now()
                batch_job.processing_time = (end_time - start_time).total_seconds()
            
            batch_job.status = 'completed'
            batch_job.completed_at = datetime.now().isoformat()
            
            logger.info(f"Completed batch job {job_id}: {batch_job.successful_files}/{batch_job.total_files} successful")
            
        except Exception as e:
            batch_job.status = 'failed'
            batch_job.errors.append(str(e))
            batch_job.completed_at = datetime.now().isoformat()
            logger.error(f"Batch job {job_id} failed: {e}")
        
        return batch_job
    
    def get_job_status(self, job_id: str) -> Optional[BatchJob]:
        """
        Get the current status of a batch job.
        
        Args:
            job_id: Job ID to check
            
        Returns:
            BatchJob object or None if not found
        """
        return self.active_jobs.get(job_id)
    
    def cancel_job(self, job_id: str) -> bool:
        """
        Cancel a running batch job.
        
        Args:
            job_id: Job ID to cancel
            
        Returns:
            True if successful, False otherwise
        """
        if job_id not in self.active_jobs:
            return False
        
        batch_job = self.active_jobs[job_id]
        if batch_job.status in ['completed', 'failed', 'cancelled']:
            return False
        
        batch_job.status = 'cancelled'
        batch_job.completed_at = datetime.now().isoformat()
        logger.info(f"Cancelled batch job {job_id}")
        
        return True
    
    def _process_resume_batch(self, batch_job: BatchJob, 
                            progress_callback: Optional[Callable] = None) -> List[ParsedResume]:
        """Process batch of resume files."""
        files = batch_job.files
        results = []
        
        if self.enable_parallel and len(files) > 1:
            # Parallel processing
            results = self._process_files_parallel(files, batch_job, progress_callback)
        else:
            # Sequential processing
            results = self._process_files_sequential(files, batch_job, progress_callback)
        
        return results
    
    def _process_jd_batch(self, batch_job: BatchJob, 
                         progress_callback: Optional[Callable] = None) -> List[ParsedJobDescription]:
        """Process batch of job description sources."""
        sources = batch_job.sources
        results = []
        
        if self.enable_parallel and len(sources) > 1:
            # Parallel processing
            results = self._process_jd_sources_parallel(sources, batch_job, progress_callback)
        else:
            # Sequential processing
            results = self._process_jd_sources_sequential(sources, batch_job, progress_callback)
        
        return results
    
    def _process_files_parallel(self, files: List[str], batch_job: BatchJob,
                              progress_callback: Optional[Callable] = None) -> List[ParsedResume]:
        """Process files in parallel using ThreadPoolExecutor."""
        results = [None] * len(files)
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_index = {
                executor.submit(self._process_single_file, file_path, batch_job.job_type): i
                for i, file_path in enumerate(files)
            }
            
            # Process completed tasks
            completed_count = 0
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                
                try:
                    result = future.result()
                    results[index] = result
                    completed_count += 1
                    
                    # Update progress
                    batch_job.processed_files = completed_count
                    if getattr(result, 'parsing_info', {}).get('success', False):
                        batch_job.successful_files += 1
                    else:
                        batch_job.failed_files += 1
                    
                    # Call progress callback
                    if progress_callback:
                        progress = self._calculate_progress(batch_job, start_time)
                        progress_callback(progress)
                    
                except Exception as e:
                    logger.error(f"Error processing file {files[index]}: {e}")
                    batch_job.failed_files += 1
                    batch_job.errors.append(f"File {files[index]}: {str(e)}")
        
        return results
    
    def _process_files_sequential(self, files: List[str], batch_job: BatchJob,
                                progress_callback: Optional[Callable] = None) -> List[ParsedResume]:
        """Process files sequentially."""
        results = []
        start_time = time.time()
        
        for i, file_path in enumerate(files):
            try:
                result = self._process_single_file(file_path, batch_job.job_type)
                results.append(result)
                
                # Update progress
                batch_job.processed_files = i + 1
                if getattr(result, 'parsing_info', {}).get('success', False):
                    batch_job.successful_files += 1
                else:
                    batch_job.failed_files += 1
                
                # Call progress callback
                if progress_callback:
                    progress = self._calculate_progress(batch_job, start_time)
                    progress_callback(progress)
                
            except Exception as e:
                logger.error(f"Error processing file {file_path}: {e}")
                batch_job.failed_files += 1
                batch_job.errors.append(f"File {file_path}: {str(e)}")
        
        return results
    
    def _process_jd_sources_parallel(self, sources: List[JDSource], batch_job: BatchJob,
                                   progress_callback: Optional[Callable] = None) -> List[ParsedJobDescription]:
        """Process JD sources in parallel."""
        results = [None] * len(sources)
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_index = {
                executor.submit(self._process_single_jd_source, source): i
                for i, source in enumerate(sources)
            }
            
            # Process completed tasks
            completed_count = 0
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                
                try:
                    result = future.result()
                    results[index] = result
                    completed_count += 1
                    
                    # Update progress
                    batch_job.processed_files = completed_count
                    if getattr(result, 'parsing_info', {}).get('success', False):
                        batch_job.successful_files += 1
                    else:
                        batch_job.failed_files += 1
                    
                    # Call progress callback
                    if progress_callback:
                        progress = self._calculate_progress(batch_job, start_time)
                        progress_callback(progress)
                    
                except Exception as e:
                    logger.error(f"Error processing JD source {sources[index].source_path}: {e}")
                    batch_job.failed_files += 1
                    batch_job.errors.append(f"JD source {sources[index].source_path}: {str(e)}")
        
        return results
    
    def _process_jd_sources_sequential(self, sources: List[JDSource], batch_job: BatchJob,
                                     progress_callback: Optional[Callable] = None) -> List[ParsedJobDescription]:
        """Process JD sources sequentially."""
        results = []
        start_time = time.time()
        
        for i, source in enumerate(sources):
            try:
                result = self._process_single_jd_source(source)
                results.append(result)
                
                # Update progress
                batch_job.processed_files = i + 1
                if getattr(result, 'parsing_info', {}).get('success', False):
                    batch_job.successful_files += 1
                else:
                    batch_job.failed_files += 1
                
                # Call progress callback
                if progress_callback:
                    progress = self._calculate_progress(batch_job, start_time)
                    progress_callback(progress)
                
            except Exception as e:
                logger.error(f"Error processing JD source {source.source_path}: {e}")
                batch_job.failed_files += 1
                batch_job.errors.append(f"JD source {source.source_path}: {str(e)}")
        
        return results
    
    def _process_single_file(self, file_path: str, job_type: str) -> ParsedResume:
        """Process a single resume file."""
        # Validate file
        validation_result = self.validator.validate_file(file_path, job_type)
        if not validation_result.is_valid:
            # Return error result
            error_result = ParsedResume(
                raw_text='',
                sections={},
                metadata={},
                file_info={'filename': Path(file_path).name},
                parsing_info={
                    'success': False,
                    'errors': validation_result.errors
                }
            )
            return error_result
        
        # Extract metadata
        metadata = self.metadata_extractor.extract_file_metadata(file_path, job_type)
        
        # Parse file
        parsed_resume = self.resume_parser.parse_resume(file_path)
        
        # Add metadata to parsed result
        parsed_resume.metadata.update(asdict(metadata))
        
        # Save metadata
        self.metadata_extractor.save_metadata(metadata)
        
        return parsed_resume
    
    def _process_single_jd_source(self, source: JDSource) -> ParsedJobDescription:
        """Process a single job description source."""
        # Parse job description
        parsed_jd = self.jd_parser.parse_job_description(source)
        
        # Extract and save metadata if successful
        if parsed_jd.parsing_info.get('success'):
            metadata = self.metadata_extractor.extract_file_metadata(
                source.source_path, 'job_description'
            )
            metadata.source_type = source.source_type
            metadata.source_id = source.source_id
            
            # Add metadata to parsed result
            parsed_jd.metadata.update(asdict(metadata))
            
            # Save metadata
            self.metadata_extractor.save_metadata(metadata)
        
        return parsed_jd
    
    def _calculate_progress(self, batch_job: BatchJob, start_time: float) -> BatchProgress:
        """Calculate progress information for batch job."""
        total = batch_job.total_files
        processed = batch_job.processed_files
        
        progress_percentage = (processed / total) * 100 if total > 0 else 0
        
        # Calculate estimated time remaining
        elapsed_time = time.time() - start_time
        if processed > 0:
            processing_rate = processed / elapsed_time
            remaining_files = total - processed
            estimated_time_remaining = remaining_files / processing_rate if processing_rate > 0 else None
        else:
            processing_rate = None
            estimated_time_remaining = None
        
        return BatchProgress(
            job_id=batch_job.job_id,
            total_files=total,
            processed_files=processed,
            successful_files=batch_job.successful_files,
            failed_files=batch_job.failed_files,
            current_file='',  # Could be enhanced to track current file
            progress_percentage=progress_percentage,
            estimated_time_remaining=estimated_time_remaining,
            processing_rate=processing_rate
        )
    
    def _generate_job_id(self, job_type: str) -> str:
        """Generate unique job ID."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        return f"{job_type}_batch_{timestamp}"
    
    def get_job_summary(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get summary statistics for a completed job.
        
        Args:
            job_id: Job ID to summarize
            
        Returns:
            Dictionary with summary statistics or None if not found
        """
        batch_job = self.active_jobs.get(job_id)
        if not batch_job:
            return None
        
        summary = {
            'job_id': job_id,
            'job_type': batch_job.job_type,
            'status': batch_job.status,
            'total_files': batch_job.total_files,
            'processed_files': batch_job.processed_files,
            'successful_files': batch_job.successful_files,
            'failed_files': batch_job.failed_files,
            'success_rate': (batch_job.successful_files / batch_job.total_files * 100) if batch_job.total_files > 0 else 0,
            'processing_time': batch_job.processing_time,
            'created_at': batch_job.created_at,
            'started_at': batch_job.started_at,
            'completed_at': batch_job.completed_at,
            'error_count': len(batch_job.errors),
            'warning_count': len(batch_job.warnings)
        }
        
        return summary
    
    def cleanup_completed_jobs(self, max_age_hours: int = 24) -> int:
        """
        Clean up completed jobs older than specified age.
        
        Args:
            max_age_hours: Maximum age in hours for jobs to keep
            
        Returns:
            Number of jobs cleaned up
        """
        cutoff_time = datetime.now().timestamp() - (max_age_hours * 3600)
        jobs_to_remove = []
        
        for job_id, batch_job in self.active_jobs.items():
            if batch_job.status in ['completed', 'failed', 'cancelled']:
                if batch_job.completed_at:
                    completed_time = datetime.fromisoformat(batch_job.completed_at).timestamp()
                    if completed_time < cutoff_time:
                        jobs_to_remove.append(job_id)
        
        for job_id in jobs_to_remove:
            del self.active_jobs[job_id]
            if job_id in self.job_results:
                del self.job_results[job_id]
        
        logger.info(f"Cleaned up {len(jobs_to_remove)} completed jobs")
        return len(jobs_to_remove)
