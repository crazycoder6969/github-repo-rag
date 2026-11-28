"""Local web UI for gitrag (`gitrag serve`)."""

from .server import WebApp, make_server, serve

__all__ = ["WebApp", "make_server", "serve"]
