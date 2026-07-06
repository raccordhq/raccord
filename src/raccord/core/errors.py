"""Raccord error hierarchy.

Every error raised by raccord library code derives from :class:`RaccordError`
so callers can catch a single type at the API boundary.
"""


class RaccordError(Exception):
    """Base class for all errors raised by raccord library code."""


class StoryPosError(RaccordError):
    """A story position could not be parsed or has invalid components."""


class NotFoundError(RaccordError):
    """A referenced record or blob does not exist."""


class BlobNotFoundError(NotFoundError):
    """A blob reference points at nothing in the blob store."""


class EntityNotFoundError(NotFoundError):
    """An entity id does not exist in the world."""


class StateNotFoundError(NotFoundError):
    """An entity state does not exist or belongs to a different entity."""


class RuleNotFoundError(NotFoundError):
    """A rule id does not exist in the world."""


class DuplicateError(RaccordError):
    """A unique name or id already exists."""


class WorldVersionError(RaccordError):
    """A world version does not match the event log it claims to describe."""


class EmptyReferencePackError(RaccordError):
    """Embeddings were requested for a state with no reference images."""


class SchemaVersionError(RaccordError):
    """The database schema version is newer than this build understands."""


class MigrationError(RaccordError):
    """A schema migration step failed and was rolled back."""


class MissingModelError(RaccordError):
    """A required model is not pinned (by content hash) in the model registry."""


class UnpinnedModelError(MissingModelError):
    """A bundle references a model the registry does not pin (M8, I2)."""


class ModelHashMismatchError(RaccordError):
    """A bundle pins a model at a hash the registry no longer records (M8, I2)."""


class UnknownModelFamilyError(RaccordError):
    """No defaults/template exist for the requested model family."""
