"""Utility class for configuring logging."""

import logging

DEFAULT_FORMAT = "%(asctime)s - %(filename)s - %(levelname)s - %(message)s"


class Logger:
    """Logging singleton class (can only have a single instance).

    This class provides a singleton instance of a logger, centralizing the configuration of the
    logger and providing a single point of access to it. Logging message severity levels can be
    configured, as well as the format of the messages.

    Attributes:
        _instance (Logger): The singleton instance of the Logger class.

    Example:
        >>> logger = Logger()
        >>> logger.info("This is an info message")
    """

    _instance = None

    def __new__(
        cls,
        level: int = logging.INFO,
        formatter: logging.Formatter = logging.Formatter(DEFAULT_FORMAT),
    ) -> "Logger":
        """Creates a new instance of the Logger class or returns the existing one.

        Args:
            level (int): The severity level of the messages to be logged. Default is
                `logging.INFO`.
            formatter (logging.Formatter): The format of the messages to be logged. Default is
                `logging.Formatter('%(asctime)s - %(filename)s - %(levelname)s - %(message)s')`.

        Returns:
            Logger: The instance of the logger.
        """
        if cls._instance is None:
            cls._instance = super(Logger, cls).__new__(cls)
            cls._instance = logging.getLogger(__name__)

            # Level
            cls._instance.setLevel(level)

            # Format and handler
            handler = logging.StreamHandler()
            handler.setFormatter(formatter)
            cls._instance.addHandler(handler)

        return cls._instance

    def info(self, message: str) -> None:
        """Logs a message with level INFO.

        Args:
            message (str): The message to be logged.
        """
        self._instance.info(message)
