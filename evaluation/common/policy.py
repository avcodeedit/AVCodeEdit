"""Policies applied only to explicit run metadata and observable missing output."""
from evaluation.common.io import read


def source_reuse_confirmed(job):
    """A detector candidate alone is not a confirmed violation."""
    if not job['run'].is_file():
        return False
    return read(job['run']).get('source_reuse_confirmed') is True
