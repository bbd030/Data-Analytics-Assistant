# Optional offline overlay. Use a dedicated build directory containing only the font.
FROM analytics-python:7
USER 0
COPY NotoSansSC-VF.ttf /opt/libs/matplotlib/mpl-data/fonts/ttf/
RUN printf '\nfont.family: DejaVu Sans, Noto Sans SC\n' >> /opt/libs/matplotlib/mpl-data/matplotlibrc
USER 65534:65534
