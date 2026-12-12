"""Domain errors exposed by :mod:`workqueue`."""


class QueueError(Exception):
    """Base class for expected queue errors."""


class ValidationError(QueueError):
    """The caller supplied an invalid value."""


class NotFound(QueueError):
    """A requested job or dependency does not exist."""


class Conflict(QueueError):
    """The requested transition conflicts with current durable state."""
