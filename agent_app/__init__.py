"""Product Catalog Research Agent (SuDu AI pre-task)."""
import logging

# Library-style logging: records reach handlers an application attaches (and pytest's caplog),
# but Python's last-resort handler never prints them into the chat. See agent_app/middleware.py.
logging.getLogger(__name__).addHandler(logging.NullHandler())
