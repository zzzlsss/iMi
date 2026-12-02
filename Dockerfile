# Container image for hosting iMi on Fly.io (see fly.toml).
# Local use doesn't need this: `panel serve IceAge_visualisation_app.py --show`.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code or data changes don't reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY IceAge_visualisation_app.py iceage_data.py ./
COPY IceAge_Original_Data/ IceAge_Original_Data/
COPY assets/ assets/

# Run as an unprivileged user.
RUN useradd --create-home imi
USER imi

EXPOSE 8080

# --warm runs the app once at startup, so the shared data is already loaded
#   when the first visitor arrives.
# --index makes the app the site's front page (no redirect).
# --allow-websocket-origin lists the addresses the app may be opened from;
#   add any custom domain here.
CMD ["panel", "serve", "IceAge_visualisation_app.py", \
     "--address", "0.0.0.0", "--port", "8080", \
     "--allow-websocket-origin", "imi-iceage.fly.dev", \
     "--index", "IceAge_visualisation_app", \
     "--warm", "--num-procs", "1"]
