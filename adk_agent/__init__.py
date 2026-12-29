try:
    from . import agent  # noqa: F401  (ADK looks for adk_agent.agent.root_agent / app)
except ModuleNotFoundError as exc:
    if not (exc.name and exc.name.startswith("google")):
        raise
