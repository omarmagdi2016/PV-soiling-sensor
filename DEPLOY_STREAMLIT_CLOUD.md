# Put the app online (free, about 10 minutes, once)

This gives a link like `https://team23-soiling.streamlit.app` that anyone can open on a phone or laptop.

1. Make a free account on https://github.com and click **New repository**: name `sensor-lab-team23`, **Public**, create.
2. On the new repository page click **uploading an existing file**, drag in **everything inside this folder**
   (`app.py`, `requirements.txt`, and the folders `core`, `views`, `data`, `assets`, `firmware`, `tools`, `tests`,
   `sample_data`), then **Commit changes**.
3. Go to https://share.streamlit.io, **Continue with GitHub**, then **Create app** → *Deploy a public app from GitHub*.
4. Repository `your-name/sensor-lab-team23`, branch `main`, main file `app.py`. Under *Advanced settings* choose
   Python **3.12**. Optionally pick a custom subdomain such as `team23-soiling`.
5. Click **Deploy**. After 2-4 minutes the link works. Send it to the team and to Dr. Roushdy.

Useful direct links once it runs:
* `.../soiling_bench` - the Team 23 page
* `.../sensor_lab?model=soiling_system` - the complete sensor in the Sensor Lab
* `.../ml_studio?model=soiling_system` - the same model in the ML Studio

The free app sleeps after a few days without visitors; the first visitor clicks *Wake up* and waits ~30 s.
