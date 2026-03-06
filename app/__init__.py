# app/__init__.py
# Makes `app` a Python package.
# All heavy state (model, index, cache) is loaded once in app/main.py lifespan
# and stored on app.state — not imported here.
