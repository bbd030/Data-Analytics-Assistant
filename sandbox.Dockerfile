FROM ros:humble-ros-core
COPY *.whl /w/
RUN python3 -c "import zipfile,glob; [zipfile.ZipFile(f).extractall('/opt/libs') for f in glob.glob('/w/*.whl')]"
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl HOME=/tmp
USER 65534:65534
ENTRYPOINT ["/usr/bin/python3","-I","-B","-c"]
