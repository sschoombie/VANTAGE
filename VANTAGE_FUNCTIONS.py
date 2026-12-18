#TO-DO 2024-2-10
# - Add a function to choose the label name
# - Export all columns if more than one label column is specified - currently only 'current_label_col' will be exported.
#add menu entry to load a folder and automatically load all the data.
#Modify so that only video can be loaded and exported as a df
#2025-10-09 Add a function to load MOV files without transforming
#Add function to load CATS tag data without formatting
#Fix sqaushed image with long videos (> 1 hr)

from scipy import signal

import tkinter as tk
from tkinter import ttk
from tkinter import filedialog as fd
from tkinter import messagebox
from tkinter.messagebox import showinfo

import cv2
from PIL import Image
from PIL import ImageTk

from scipy.io.wavfile import read

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

from matplotlib.widgets import Slider

import pandas as pd
from datetime import datetime,timedelta,timezone

import sys
import numpy as np
import os
import glob
import math

from pytz import utc

import struct
import json
import time
import re

from Data_Frame import Data_Frame

#This is only for YOLO models
try:
    from ultralytics import YOLO
except (ImportError, OSError) as e: #OSError: torch could not load its DLLs (e.g. missing Visual C++ Redistributable)
    print("ultralytics/torch could not be loaded - YOLO models won't be available:", e)

#############################################
# Shared helpers                            #
#############################################
#Video file types that VANTAGE works with (any letter case)
VIDEO_EXTS = (".mp4", ".mov", ".avi")
VIDEO_FILE_TYPES = (('Video files', '*.mp4 *.MP4 *.mov *.MOV *.avi *.AVI'),('All files', '*.*'))

#############################################################
# Video frame index and frame labels                        #
#                                                           #
# Frame index: the real timestamp of every frame, read once #
# with OpenCV and saved next to the video as                #
# <video>_frames.csv. Frame times come from this index      #
# instead of frame/fps, so videos are used as they are      #
# (no conversion to a fixed frame rate).                    #
#                                                           #
# Frame labels: annotations are saved on the video frames,  #
# as label columns (0 = no label) in the frame table of     #
# <video>_frames.csv - not on the data rows. The label      #
# columns in the data are rebuilt from them and the video   #
# sync, so changing a sync moves the labels with it.        #
#                                                           #
# Clip information: the start time of the first frame       #
# (camera clock) and the sync of each video are kept in     #
# header lines of its <video>_frames.csv (# key=value).     #
# There is no vt.csv any more. A project of an older        #
# VANTAGE is converted only if the user agrees; its files    #
# are kept, renamed vt_old.csv and <data>_OUT_old.csv.      #
#                                                           #
# Frame checks: when a video is indexed, every frame is     #
# also measured once (columns after t_s, see FRAME_CHECKS)  #
# and the squashed image (<video>_squash.jpg) is made from  #
# the same pass, so frames need not be read again later.    #
#############################################################
INDEX_SUFFIX = "_frames.csv"
LABEL_COLUMNS = ["vid", "frame", "t_s", "label_col", "value"]
#Per-frame measurements saved in the frame table (they are not labels):
#  brightness  mean grey level (0-255) of the frame
#  contrast    spread (standard deviation) of the grey levels
#  sharpness   variance of the Laplacian - fine edge detail; low values = blurred
#  motion      mean grey-level change from the previous frame (empty for the first frame)
#  squash_b/g/r  mean colour of the pixel row at 30% of the frame height (the squashed image)
#brightness, contrast, sharpness and motion are measured on a 160x120 grey copy of the frame.
FRAME_CHECKS = ["brightness", "contrast", "sharpness", "motion", "squash_b", "squash_g", "squash_r"]
CHECK_SIZE = (160, 120)
SQUASH_ROW = 0.3          #pixel row (fraction of the frame height) used for the squashed image
SQUASH_HEIGHT = 100       #height (pixels) of the saved squashed image; every row is the same
SQUASH_SUFFIX = "_squash.jpg"


#############################################
# Frame index                               #
#############################################
class VideoIndex:
    #Timestamps (seconds from the start of the video) of every frame that OpenCV can decode
    def __init__(self, times):
        self.times = np.asarray(times, dtype = float)
        self.n_frames = len(self.times)
        steps = np.diff(self.times)
        #Typical time between frames (the median ignores the odd dropped or doubled frame)
        self.frame_step = float(np.median(steps)) if len(steps) else 0.04
        if self.frame_step <= 0:
            self.frame_step = 0.04
        #The last frame is shown for one frame step
        self.duration = (float(self.times[-1]) + self.frame_step) if self.n_frames else 0.0
        #Average frame rate (frames that exist / duration). Lower than the nominal rate
        #(1 / frame_step) when the camera dropped frames, e.g. AVI files with missing frames.
        self.fps = self.n_frames / self.duration if self.duration > 0 else 1.0 / self.frame_step
        self.nominal_fps = 1.0 / self.frame_step
        #Half the shortest time between frames: a frame read within this of its index time is the right frame
        self.tolerance = (float(np.min(steps)) if len(steps) else self.frame_step) / 2

    def time_of(self, frame):
        #Time (s) of a frame from the start of the video; frames outside the video are clamped
        frame = int(min(max(frame, 0), self.n_frames - 1))
        return float(self.times[frame])

    def frame_at(self, seconds):
        #Frame shown at a time (s) from the start of the video (the last frame that started at or before it)
        seconds = np.asarray(seconds, dtype = float)
        frames = np.searchsorted(self.times, seconds + 1e-6, side = "right") - 1
        return np.clip(frames, 0, self.n_frames - 1)


def index_path(video_path):
    return os.path.splitext(video_path)[0] + INDEX_SUFFIX


def _video_stamp(video_path):
    #Size of the video file - used to check that a saved index belongs to this video
    return str(os.path.getsize(video_path))


def frame_checks(frame, prev_small):
    #Measurements of one decoded frame (FRAME_CHECKS order) and its small grey copy (for the next frame's motion)
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), CHECK_SIZE, interpolation = cv2.INTER_AREA)
    small16 = small.astype(np.int16)
    motion = np.nan if prev_small is None else float(np.abs(small16 - prev_small).mean())
    row = frame[int(frame.shape[0] * SQUASH_ROW)].reshape(-1, frame.shape[-1] if frame.ndim == 3 else 1).mean(axis = 0)
    if len(row) < 3:
        row = np.repeat(row[:1], 3)
    values = [float(small.mean()), float(small.std()), float(cv2.Laplacian(small, cv2.CV_64F).var()), motion,
              float(row[0]), float(row[1]), float(row[2])]
    return values, small16


def checks_table(values):
    #Frame checks (one list per frame) as a table with rounded values
    checks = pd.DataFrame(values, columns = FRAME_CHECKS, dtype = float)
    return checks.round({"brightness": 2, "contrast": 2, "sharpness": 1, "motion": 2,
                         "squash_b": 1, "squash_g": 1, "squash_r": 1})


def scan_video(video_path, progress = None):
    #Read every frame with OpenCV once: its timestamp (CAP_PROP_POS_MSEC) and its frame checks.
    #progress(done, total) is called now and then; return False from it to cancel.
    #Returns (times, checks table), or None if the video could not be read or the scan was cancelled.
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    times, values, prev = [], [], None
    while cap.grab():
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        ok, frame = cap.retrieve()
        if ok and frame is not None:
            row, prev = frame_checks(frame, prev)
        else:
            row, prev = [np.nan] * len(FRAME_CHECKS), None    #frame could not be decoded
        values.append(row)
        if progress is not None and len(times) % 100 == 0:
            if progress(len(times), total) is False:
                cap.release()
                return None
    cap.release()
    if not times:
        return None
    return np.asarray(times), checks_table(values)


def build_index(video_path, progress = None):
    #Read every frame with OpenCV: its timestamp, and the frame checks (kept as index.checks).
    #progress(done, total) is called now and then; return False from it to cancel.
    #Returns a VideoIndex, or None if the video could not be read or the build was cancelled.
    scan = scan_video(video_path, progress)
    if scan is None:
        return None
    times, checks = scan
    #Timestamps must increase - if the container gave none (all zero), fall back to the nominal frame rate
    if len(times) > 1 and not np.all(np.diff(times) > 0):
        print(f"{os.path.basename(video_path)}: frame timestamps are not increasing - using the nominal frame rate")
        fps = cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FPS) or 25.0
        times = np.arange(len(times)) / fps
    index = VideoIndex(times)
    index.checks = checks
    return index


def squash_path(video_path):
    return os.path.splitext(video_path)[0] + SQUASH_SUFFIX


def write_squash(video_path, checks, fps):
    #Save the squashed image of a video from its frame checks: one pixel column per frame, coloured with
    #the mean colour of the frame's squash row, smoothed with a 1 s rolling maximum (as before).
    #Returns False if there are no squash values.
    if checks is None or not all(c in checks.columns for c in ("squash_b", "squash_g", "squash_r")) or len(checks) == 0:
        return False
    window = max(int(round(fps)), 1)
    colours = checks[["squash_b", "squash_g", "squash_r"]].astype(float).ffill().fillna(0)
    colours = colours.rolling(window, min_periods = 1).max().clip(0, 255).round().astype(np.uint8).values
    img = np.repeat(colours[np.newaxis, :, :], SQUASH_HEIGHT, axis = 0)     #height x frames x BGR
    path = squash_path(video_path)
    tmp = os.path.splitext(path)[0] + ".tmp.jpg"
    if not cv2.imwrite(tmp, img):
        print(f"Could not save {os.path.basename(path)}")
        return False
    os.replace(tmp, path)
    print(f"Squashed image saved: {os.path.basename(path)}")
    return True


def save_index(video_path, index):
    #Save the frame index; the clip information already in the file (start time, sync) is kept
    info = read_clip_info(video_path)
    path = index_path(video_path)
    with open(path + ".tmp", "w", newline = "") as f:
        f.write(_clip_header(f"# video_size={_video_stamp(video_path)}", info))
        table = pd.DataFrame({"frame": np.arange(index.n_frames), "t_s": np.round(index.times, 6)})
        checks = getattr(index, "checks", None)
        if checks is not None and len(checks) == index.n_frames:
            table = pd.concat([table, checks.reset_index(drop = True)], axis = 1)
        table.to_csv(f, index = False, lineterminator = "\n")
    os.replace(path + ".tmp", path)


#############################################
# Clip information (start time and sync)    #
#############################################
CLIP_KEYS = ("camera_start", "start_source", "synced", "sync_start")
CLIP_NOTE = "# VANTAGE frame index of this video. It also holds the video's start time and sync - do not delete it."

def _clip_header(size_line, info):
    #Header lines of a _frames.csv file: video size (if the index is there), a note, then key=value lines
    lines = ([size_line] if size_line else []) + [CLIP_NOTE]
    lines += [f"# {key}={info[key]}" for key in CLIP_KEYS if str(info.get(key, "")).strip() not in ("", "nan", "NaT", "None")]
    return "\n".join(lines) + "\n"

def read_clip_info(video_path):
    #Clip information saved in the header of <video>_frames.csv: {key: text}. Empty if there is none.
    info = {}
    path = index_path(video_path)
    if not os.path.exists(path):
        return info
    try:
        with open(path) as f:
            for line in f:
                if not line.startswith("#"):
                    break
                key, sep, value = line[1:].strip().partition("=")
                if sep and key.strip() in CLIP_KEYS:
                    info[key.strip()] = value.strip()
    except OSError as e:
        print(f"Could not read {path}: {e}")
    return info

def write_clip_info(video_path, info):
    #Save the clip information in the header of <video>_frames.csv, keeping the frame index below it.
    #If the video has no index yet, a file with only the header is written (the index is added when built).
    #Written to a temporary file first, so the file is never left half written.
    path = index_path(video_path)
    size_line, body = None, []
    if os.path.exists(path):
        with open(path, newline = "") as f:
            lines = f.readlines()
        if lines and lines[0].startswith("# video_size="):
            size_line = lines[0].rstrip("\r\n")
        body = [line for line in lines if not line.startswith("#")]
    with open(path + ".tmp", "w", newline = "") as f:
        f.write(_clip_header(size_line, info))
        f.writelines(body)
    os.replace(path + ".tmp", path)

def _clip_time(text):
    #A saved time (text) as a UTC timestamp, or NaT
    if text in (None, ""):
        return pd.NaT
    try:
        return pd.Timestamp(pd.to_datetime(text, utc = True))
    except (ValueError, TypeError):
        return pd.NaT

def clip_table(wd, extra = None):
    #Table of all videos in the folder with their start times and syncs, from the _frames.csv headers
    #(the table VANTAGE works with in memory, dat.vt). 'extra' {video: info} overrides what the files hold.
    #Columns: vid, vid_start_date (start on the data clock, when synced), Timestamp (first frame on the
    #camera clock), video_offset (s), set (1 = synced), start_source (how the start time was confirmed)
    rows = []
    for video in list_videos(wd):
        info = read_clip_info(wd + "/" + video)
        if extra and video in extra:
            info.update(extra[video])
        synced = str(info.get("synced", "0")).strip() == "1"
        camera = _clip_time(info.get("camera_start"))
        start = _clip_time(info.get("sync_start")) if synced else pd.NaT
        rows.append({"vid": video,
                     "vid_start_date": start,
                     "Timestamp": camera,
                     "video_offset": (start - camera).total_seconds() if pd.notna(start) and pd.notna(camera) else np.nan,
                     "set": 1 if synced and pd.notna(start) else 0,
                     "start_source": info.get("start_source") or None})
    vt = pd.DataFrame(rows, columns = ["vid", "vid_start_date", "Timestamp", "video_offset", "set", "start_source"])
    #Nanosecond UTC times, so any time can be stored without losing digits
    for col in ("vid_start_date", "Timestamp"):
        vt[col] = pd.to_datetime(vt[col], utc = True).dt.as_unit("ns")
    vt["start_source"] = vt["start_source"].astype(object)
    return vt

def clip_info_from_row(vt, row):
    #The clip information (as saved) of one row of the video table
    info = {}
    if pd.notna(vt.loc[row, "Timestamp"]):
        info["camera_start"] = str(pd.Timestamp(vt.loc[row, "Timestamp"]))
    source = vt.loc[row, "start_source"]
    if pd.notna(source) and str(source).strip() not in ("", "nan"):
        info["start_source"] = str(source).strip()
    if pd.notna(vt.loc[row, "set"]) and int(vt.loc[row, "set"]) == 1 and pd.notna(vt.loc[row, "vid_start_date"]):
        info["synced"] = "1"
        info["sync_start"] = str(pd.Timestamp(vt.loc[row, "vid_start_date"]))
    return info

def read_old_vt(vt_file, wd):
    #Start times and syncs from an old vt.csv: {video file: info}. Rows are matched to the videos in the folder
    #by name (an older vt.csv may list .mp4 names for .avi files).
    old = pd.read_csv(vt_file)
    for col in ("vid_start_date", "Timestamp"):
        if col in old.columns:
            old[col] = pd.to_datetime(old[col], format = "mixed", utc = True, errors = "coerce")
        else:
            old[col] = pd.NaT
    if "start_source" not in old.columns:
        old["start_source"] = None
    #The camera start saved by the older VANTAGE counts as confirmed (it is not asked again)
    old["start_source"] = old["start_source"].astype(object)
    has_start = old["Timestamp"].notna() & old["start_source"].isna()
    old.loc[has_start, "start_source"] = "vt.csv"
    if "set" not in old.columns:
        old["set"] = 0
    infos = {}
    for row in range(len(old)):
        video = find_video_file(wd, old.loc[row, "vid"])
        if video is not None:
            infos[video] = clip_info_from_row(old, row)
    return infos


def load_index(video_path):
    #Saved index for a video, or None if there is none (or it belongs to an older version of the file)
    path = index_path(video_path)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            first = f.readline().strip()
        if first != f"# video_size={_video_stamp(video_path)}":
            if first.startswith("# video_size="):
                print(f"{os.path.basename(path)} does not match the video - rebuilding the frame index")
            return None
        df = pd.read_csv(path, comment = "#")
        return VideoIndex(df["t_s"].values)
    except (OSError, ValueError, KeyError) as e:
        print(f"Could not read {path}: {e}")
        return None


def table_columns(video_path):
    #Column names of a video's frame table (read from the file's first table line only)
    path = index_path(video_path)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                return [c.strip() for c in line.strip().split(",")]
    return []


def has_frame_checks(video_path):
    columns = table_columns(video_path)
    return all(c in columns for c in FRAME_CHECKS)


def add_frame_checks(video_path, index, progress = None):
    #Add the frame checks (and the squashed image, if there is none) to a video indexed before frame checks
    #existed. The frame numbers, times and labels in the file are kept as they are; the checks are only added
    #if the video gives the same frames as its index. Returns True if they were added.
    name = os.path.basename(video_path)
    print("Checking frames: " + name)
    scan = scan_video(video_path, progress)
    if scan is None:
        return False
    times, checks = scan
    if len(times) != index.n_frames or np.max(np.abs(times - index.times)) > index.tolerance:
        print(f"{name}: the frames read now do not match the frame index - frame checks not added")
        return False
    path = index_path(video_path)
    table = read_frame_table(video_path)
    if table is None or len(table) != len(checks):
        return False
    with open(path, newline = "") as f:
        header = [line for line in f.readlines() if line.startswith("#")]
    others = [c for c in table.columns if c not in ("frame", "t_s") and c not in FRAME_CHECKS]
    table = pd.concat([table[["frame", "t_s"]], checks, table[others]], axis = 1)
    with open(path + ".tmp", "w", newline = "") as f:
        f.writelines(header)
        table.to_csv(f, index = False, lineterminator = "\n")
    os.replace(path + ".tmp", path)
    if not os.path.exists(squash_path(video_path)):
        write_squash(video_path, checks, index.nominal_fps)
    return True


def get_index(video_path, progress = None):
    #The frame index of a video: the saved one, otherwise built (and saved, with the frame checks and
    #the squashed image). A saved index without frame checks gets them added.
    #Never rebuilt over frame labels: if a labelled video file has changed, returns None.
    index = load_index(video_path)
    if index is None and labelled_video_changed(video_path):
        print(changed_video_message(video_path))
        return None
    if index is None:
        print("Building frame index: " + os.path.basename(video_path))
        index = build_index(video_path, progress)
        if index is not None:
            save_index(video_path, index)
            write_squash(video_path, index.checks, index.nominal_fps)
            print(f"  {index.n_frames} frames, {index.duration:.2f} s, {index.fps:.3f} fps")
    elif not has_frame_checks(video_path):
        add_frame_checks(video_path, index, progress)
    return index


def _seek_before(cap, target, tolerance):
    #Seek to a frame at or before 'target' (seconds) and read it. OpenCV's seek can overshoot when
    #frames are missing (it counts nominal frame slots), so aim early and go further back if needed.
    #Returns (success, image, time of the frame read).
    back = 1.0
    for _ in range(8):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(target - back, 0.0) * 1000.0)
        s, image = cap.read()
        got = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if s and got <= target + tolerance:
            return s, image, got
        if target - back <= 0:
            break
        back *= 2
    return s, image, got

#Last frame read through seek_read, per VideoCapture (id -> frame number).
#OpenCV's own frame position (CAP_PROP_POS_FRAMES) cannot be used: after a seek it counts
#nominal frame slots, which differs from the frame number when the video has missing frames.
_last_read = {}

def seek_read(cap, index, frame):
    #Read a frame by its number in the frame index and check (by its timestamp) that it is the right one.
    #Reads on from the previous frame when possible (playback), otherwise seeks by time.
    #Returns (success, image) like cap.read().
    frame = int(frame)
    if index is None or not (0 <= frame < index.n_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        return cap.read()
    tolerance = index.tolerance
    def current():
        #Frame last read from this capture, if we know it (and nothing else has read from it since)
        last = _last_read.get(id(cap))
        if last is not None and cap.get(cv2.CAP_PROP_POS_FRAMES) > 0 and abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 - index.times[last]) <= tolerance:
            return last
        return None

    last = current()
    if last is not None and 0 < frame - last <= 30:
        #Read on (normal playback or a short step forward)
        for _ in range(frame - last - 1):
            if not cap.grab():
                _last_read.pop(id(cap), None)
                return False, None
        s, image = cap.read()
        got = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    else:
        s, image, got = _seek_before(cap, index.times[frame], tolerance)
        #Read on to the frame (the time OpenCV reports always matches the image it returns)
        while s and got < index.times[frame] - tolerance:
            s, image = cap.read()
            got = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    if not s or abs(got - index.times[frame]) > tolerance:
        print(f"Warning: asked for frame {frame} ({index.times[frame]:.3f} s) but got {got:.3f} s")
        _last_read.pop(id(cap), None)
        return s, image
    _last_read[id(cap)] = frame
    return s, image


#############################################
# Frame labels (in each _frames.csv)       #
#############################################
def empty_labels():
    return pd.DataFrame({"vid": pd.Series(dtype = object), "frame": pd.Series(dtype = int),
                         "t_s": pd.Series(dtype = float), "label_col": pd.Series(dtype = object),
                         "value": pd.Series(dtype = int)})


def read_frame_table(video_path):
    #The frame table of a video's _frames.csv (frame, t_s and one column per label), or None if there is none
    path = index_path(video_path)
    if not os.path.exists(path):
        return None
    try:
        table = pd.read_csv(path, comment = "#")
    except pd.errors.EmptyDataError:
        return None      #only header lines (start time / sync saved before the index was built)
    if "frame" not in table.columns or "t_s" not in table.columns:
        return None
    return table


def labels_in_table(video, table):
    #Frame labels (rows of the label table) in a video's frame table
    parts = []
    for col in table.columns:
        if col in ("frame", "t_s") or col in FRAME_CHECKS:
            continue
        values = pd.to_numeric(table[col], errors = "coerce").fillna(0).astype(int)
        rows = np.flatnonzero(values.values != 0)
        if len(rows):
            parts.append(pd.DataFrame({"vid": video, "frame": table["frame"].values[rows].astype(int),
                                       "t_s": table["t_s"].values[rows], "label_col": str(col),
                                       "value": values.values[rows]}))
    return pd.concat(parts, ignore_index = True) if parts else empty_labels()


def has_frame_labels(video_path):
    table = read_frame_table(video_path)
    return table is not None and len(labels_in_table("", table)) > 0


def labelled_video_changed(video_path):
    #True if the video file is not the one its frame index (and labels) were made from
    path = index_path(video_path)
    if not os.path.exists(path):
        return False
    with open(path) as f:
        first = f.readline().strip()
    return (first.startswith("# video_size=") and first != f"# video_size={_video_stamp(video_path)}"
            and has_frame_labels(video_path))


def changed_video_message(video_path):
    return (f"{os.path.basename(video_path)} has changed since it was labelled (the file size is different), "
            f"so its frame labels may no longer match its frames.\n\n"
            f"The video is not used and its labels are kept unchanged in {os.path.basename(index_path(video_path))}. "
            f"Put back the original video file to use it again.")


def load_frame_labels(wd):
    #All frame labels of the videos in a folder, from their _frames.csv files
    parts = []
    for video in list_videos(wd):
        table = read_frame_table(wd + "/" + video)
        if table is not None:
            parts.append(labels_in_table(video, table))
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index = True)[LABEL_COLUMNS] if parts else empty_labels()


def write_frame_labels(video_path, labels):
    #Save the frame labels of one video as label columns in its _frames.csv (header lines are kept).
    #Returns False if the video has no frame index to hold them.
    path = index_path(video_path)
    table = read_frame_table(video_path)
    if table is None:
        return False
    with open(path, newline = "") as f:
        header = [line for line in f.readlines() if line.startswith("#")]
    table = table[["frame", "t_s"] + [c for c in FRAME_CHECKS if c in table.columns]].copy()
    for col in dict.fromkeys(labels["label_col"]):
        lab = labels[labels["label_col"] == col]
        values = np.zeros(len(table), dtype = int)
        inside = (lab["frame"].values >= 0) & (lab["frame"].values < len(table))
        values[lab["frame"].values[inside]] = lab["value"].values[inside]
        if (~inside).any():
            print(f"{os.path.basename(video_path)}: {int((~inside).sum())} labels on frames that do not exist - not saved")
        table[col] = values
    with open(path + ".tmp", "w", newline = "") as f:
        f.writelines(header)
        table.to_csv(f, index = False, lineterminator = "\n")
    os.replace(path + ".tmp", path)
    return True


def save_frame_labels(dat):
    #Save the frame labels of every video whose labels changed since they were loaded or last saved
    if dat.view_only or getattr(dat, "labels", None) is None or dat.wd is None:
        return
    saved = getattr(dat, "labels_saved", None)
    if saved is None:
        saved = empty_labels()
    def of(table, video):
        return (table.loc[table["vid"] == video, ["frame", "label_col", "value"]]
                .sort_values(["label_col", "frame"]).reset_index(drop = True))
    dirty = set(getattr(dat, "meta_dirty", set()))       #videos with changed label metadata (e.g. unsure flag)
    for video in sorted(set(dat.labels["vid"]) | set(saved["vid"])):
        now = of(dat.labels, video)
        if now.astype(str).equals(of(saved, video).astype(str)):
            continue
        file = find_video_file(dat.wd, video)
        if file is None:
            print(f"{video} is not in the video directory - its {len(now)} labels are not saved")
            continue
        path = dat.wd + "/" + file
        if read_frame_table(path) is None and video_index_for(dat, path) is None:
            print(f"{video}: no frame index - its labels are not saved")
            continue
        if write_frame_labels(path, dat.labels[dat.labels["vid"] == video]):
            print(f"{video}: {len(now)} frame labels saved")
            dirty.add(video)
    #COCO files (labels + metadata) of the videos whose labels or metadata changed
    for video in sorted(dirty):
        if write_video_coco(dat, video):
            print(f"{video}: COCO file saved")
    dat.meta_dirty = set()
    dat.labels_saved = dat.labels.copy()


#############################################
# Label scheme, label metadata and COCO     #
#############################################
#Every whole-frame label (the label columns of each _frames.csv) is also kept in <video>_coco.json, a COCO
#file next to the video, with its metadata: who made it (observer), when, how (source: key, BORIS, OUT file,
#existing) and whether the observer was unsure. The COCO images are the labelled frames (with their time
#and frame metrics); a whole-frame label is an annotation with a box covering the whole frame. Other
#annotations in the file (boxes - not made by VANTAGE yet) are kept when the file is rewritten.
#The categories come from label_scheme.json in the video folder: a name for every label column + code.
VANTAGE_VERSION = "1.03"
SCHEME_FILE = "label_scheme.json"
COCO_SUFFIX = "_coco.json"
USER_FILE = os.path.join(os.path.expanduser("~"), ".vantage_user.json")

def coco_path(video_path):
    return os.path.splitext(video_path)[0] + COCO_SUFFIX

def write_json(path, data):
    #Write a JSON file in one step (a crash leaves the old file, never half a file)
    with open(path + ".tmp", "w", encoding = "utf-8") as f:
        json.dump(data, f, indent = 1, ensure_ascii = False)
    os.replace(path + ".tmp", path)

def read_json(path, set_aside = False):
    #A JSON file, or None if it is missing or unreadable. set_aside = True (only for VANTAGE's own label files,
    #which are rewritten from the labels): an unreadable file is renamed, so it is kept and not overwritten.
    #Any other file (e.g. one the user chose) is never renamed.
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding = "utf-8") as f:
            return json.load(f)
    except (OSError, ValueError, UnicodeDecodeError) as e:
        if not set_aside:
            print(f"Could not read {os.path.basename(path)} ({e})")
            return None
        bad = os.path.splitext(path)[0] + "_unreadable.json"
        print(f"Could not read {os.path.basename(path)} ({e}) - kept as {os.path.basename(bad)}")
        try:
            os.replace(path, bad)
        except OSError:
            pass
        return None

def load_scheme(wd):
    #The label scheme of a video folder: {"scheme_version", "categories": [{id, label_col, code, name, description}]}
    scheme = read_json(wd + "/" + SCHEME_FILE, set_aside = True) if wd else None
    if not isinstance(scheme, dict) or not isinstance(scheme.get("categories"), list):
        scheme = {"scheme_version": 0, "categories": []}
    return scheme

def save_scheme(dat, scheme):
    if dat.view_only or dat.wd is None:
        return
    scheme["vantage_version"] = VANTAGE_VERSION
    write_json(dat.wd + "/" + SCHEME_FILE, scheme)

def scheme_category(scheme, label_col, code):
    for cat in scheme["categories"]:
        if cat["label_col"] == label_col and int(cat["code"]) == int(code):
            return cat
    return None

def category_name(dat, label_col, code):
    #Name of a label (label column + code), e.g. 'prey capture'; the column and code if it has no name
    cat = scheme_category(dat.scheme, label_col, code) if getattr(dat, "scheme", None) else None
    return cat["name"] if cat else f"{label_col} {label_text(code)}"

def add_categories(dat, pairs, names = None, ask = False):
    #Make sure every (label column, code) in 'pairs' is in the label scheme. New ones are named from 'names'
    #{(col, code): name}, else asked (ask = True, manual labelling), else '<column> <code>'. Saves the scheme
    #(new version) if anything was added. Returns the number added.
    if getattr(dat, "scheme", None) is None:
        dat.scheme = load_scheme(dat.wd)
    added = 0
    for col, code in dict.fromkeys((str(c), int(v)) for c, v in pairs):
        if code == 0 or scheme_category(dat.scheme, col, code) is not None:
            continue
        name, description = (names or {}).get((col, code)), ""
        if name is None and ask:
            answer = ask_category_name(dat, col, code)
            if answer is not None:
                name, description = answer
        cat_id = max([c["id"] for c in dat.scheme["categories"]] + [0]) + 1
        dat.scheme["categories"].append({"id": cat_id, "label_col": col, "code": code,
                                         "name": name or f"{col} {code}", "description": description})
        added += 1
    if added:
        dat.scheme["scheme_version"] = int(dat.scheme.get("scheme_version", 0)) + 1
        save_scheme(dat, dat.scheme)
    return added

def ask_category_name(dat, label_col, code):
    #Window asking the name (and a description) of a new label code. Returns (name, description) or None.
    try:
        root = dat.video_frame.winfo_toplevel()
    except (AttributeError, tk.TclError):
        return None
    result = []
    w = tk.Toplevel(root)
    w.title("New label")
    w.attributes('-topmost', True)
    tk.Label(w, text = f"Label {code} in column '{label_col}' has no name yet. What does it mean?").grid(row = 0, column = 0, columnspan = 2, padx = 10, pady = 5)
    tk.Label(w, text = "Name").grid(row = 1, column = 0, sticky = "e")
    name = tk.Entry(w, width = 40)
    name.insert(0, f"{label_col} {code}")
    name.grid(row = 1, column = 1, padx = 5)
    tk.Label(w, text = "Description").grid(row = 2, column = 0, sticky = "e")
    desc = tk.Entry(w, width = 40)
    desc.grid(row = 2, column = 1, padx = 5, pady = 5)
    def ok():
        result.append((name.get().strip() or f"{label_col} {code}", desc.get().strip()))
        w.destroy()
    tk.Button(w, text = "OK", width = 12, command = ok).grid(row = 3, column = 0, columnspan = 2, pady = 5)
    name.bind("<Return>", lambda event: ok())
    name.focus_set()
    name.select_range(0, "end")
    w.grab_set()
    root.wait_window(w)
    give_back_focus(root)
    return result[0] if result else None

def ask_observer(dat):
    #Window asking the observer's name (who is labelling). Returns the name or None.
    try:
        root = dat.video_frame.winfo_toplevel()
    except (AttributeError, tk.TclError):
        return None
    result = []
    w = tk.Toplevel(root)
    w.title("Observer")
    w.attributes('-topmost', True)
    tk.Label(w, text = "Who is labelling? Your name or initials are saved with every label you make.").pack(padx = 10, pady = 5)
    entry = tk.Entry(w, width = 30)
    entry.insert(0, getattr(dat, "observer", "") or "")
    entry.pack(padx = 10)
    def ok():
        if entry.get().strip():
            result.append(entry.get().strip())
            w.destroy()
    tk.Button(w, text = "OK", width = 12, command = ok).pack(pady = 5)
    entry.bind("<Return>", lambda event: ok())
    entry.focus_set()
    w.grab_set()
    root.wait_window(w)
    give_back_focus(root)
    return result[0] if result else None

def get_observer(dat, change = False):
    #The observer (asked the first time and remembered on this computer; change = True asks again)
    if not change and getattr(dat, "observer", None):
        return dat.observer
    if not change:
        saved = read_json(USER_FILE) or {}
        if saved.get("observer"):
            dat.observer = saved["observer"]
            return dat.observer
    name = ask_observer(dat)
    if name:
        dat.observer = name
        save_user_setting("observer", name)
    return getattr(dat, "observer", None) or ""

def note_labels(dat, video, frames, label_col, value, source, observer = "", unsure = False, score = None):
    #Metadata of labels just made (value 0: labels removed). Saved in the video's COCO file with the labels.
    meta = dat.__dict__.setdefault("label_meta", {})
    created = datetime.now(timezone.utc).isoformat(timespec = "seconds")
    for frame in np.atleast_1d(frames):
        key = (video, int(frame), label_col)
        if value == 0:
            meta.pop(key, None)
        else:
            meta[key] = {"observer": observer, "created": created, "source": source, "unsure": bool(unsure), "score": score}
    dat.__dict__.setdefault("meta_dirty", set()).add(video)

def label_meta(dat, video, frame, label_col):
    #Metadata of a label (a label made before metadata was kept: source 'existing')
    return getattr(dat, "label_meta", {}).get((video, int(frame), label_col),
           {"observer": "", "created": None, "source": "existing", "unsure": False, "score": None})

def load_label_meta(wd):
    #Metadata of the whole-frame labels of every video in a folder, from their COCO files
    meta = {}
    for video in list_videos(wd):
        coco = read_json(coco_path(wd + "/" + video), set_aside = True)
        if not isinstance(coco, dict):
            continue
        frames = {im["id"]: im.get("frame") for im in coco.get("images", [])}
        for ann in coco.get("annotations", []):
            if ann.get("whole_frame") and frames.get(ann.get("image_id")) is not None:
                meta[(video, int(frames[ann["image_id"]]), ann.get("label_col"))] = {
                    k: ann.get(k) for k in ("observer", "created", "source", "unsure", "score")}
    return meta

def video_frame_size(path):
    cap = cv2.VideoCapture(path)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return size

def coco_image_name(video, frame):
    return f"images/{os.path.splitext(video)[0]}_f{int(frame):06d}.jpg"

def coco_entries(dat, video, labels):
    #COCO images and annotations of a video's whole-frame labels (labels: rows of dat.labels of this video).
    #Image ids are frame + 1. Returns (images, annotations, info) - annotation ids still to be numbered.
    path = dat.wd + "/" + video
    width, height = video_frame_size(path)
    table = read_frame_table(path)
    clip = read_clip_info(path)
    camera = _clip_time(clip.get("camera_start"))
    start = video_start(dat, video) if hasattr(dat, "vt") else None
    images, annotations = [], []
    for frame, group in labels.sort_values(["frame", "label_col"]).groupby("frame", sort = True):
        frame = int(frame)
        t_s = float(group["t_s"].iloc[0])
        image = {"id": frame + 1, "file_name": coco_image_name(video, frame), "width": width, "height": height,
                 "video": video, "frame": frame, "t_s": round(t_s, 6),
                 "camera_time": (camera + pd.Timedelta(seconds = t_s)).isoformat() if pd.notna(camera) else None,
                 "data_time": (pd.Timestamp(start) + pd.Timedelta(seconds = t_s)).isoformat() if start is not None and pd.notna(start) else None}
        if table is not None and frame < len(table):
            row = table.iloc[frame]
            image["frame_metrics"] = {k: (None if pd.isna(row[c]) else float(row[c])) for k, c in
                                      (("brightness", "brightness"), ("contrast", "contrast"), ("sharpness", "sharpness"), ("motion", "motion"),
                                       ("blue", "squash_b"), ("green", "squash_g"), ("red", "squash_r")) if c in table.columns}
        images.append(image)
        for _, lab in group.iterrows():
            cat = scheme_category(dat.scheme, lab["label_col"], lab["value"])
            annotations.append(dict({"image_id": frame + 1, "category_id": cat["id"] if cat else None,
                                     "bbox": [0, 0, width, height], "area": width * height, "iscrowd": 0, "segmentation": [],
                                     "whole_frame": True, "label_col": lab["label_col"], "code": int(lab["value"])},
                                    **label_meta(dat, video, frame, lab["label_col"])))
    info = {"description": f"VANTAGE labels of {video}", "vantage_version": VANTAGE_VERSION,
            "scheme_version": dat.scheme.get("scheme_version"), "date_created": datetime.now(timezone.utc).isoformat(timespec = "seconds"),
            "video": video, "camera_start": clip.get("camera_start"), "start_source": clip.get("start_source"),
            "synced": str(clip.get("synced", "0")) == "1", "sync_start": clip.get("sync_start")}
    return images, annotations, info

def coco_categories(scheme, used = None):
    return [{"id": c["id"], "name": c["name"], "supercategory": c["label_col"], "label_col": c["label_col"],
             "code": int(c["code"]), "description": c.get("description", "")}
            for c in scheme["categories"] if used is None or c["id"] in used]

def write_video_coco(dat, video):
    #(Re)write a video's COCO file from its current labels and their metadata. Annotations in the file that are
    #not whole-frame labels (boxes) are kept.
    if dat.view_only or dat.wd is None or getattr(dat, "labels", None) is None:
        return False
    file = find_video_file(dat.wd, video)
    if file is None:
        return False
    labels = dat.labels[dat.labels["vid"] == video]
    add_categories(dat, zip(labels["label_col"], labels["value"]))
    images, annotations, info = coco_entries(dat, file, labels)
    old = read_json(coco_path(dat.wd + "/" + file), set_aside = True) or {}
    keep = [a for a in old.get("annotations", []) if not a.get("whole_frame")]
    have = {im["id"] for im in images}
    images += [im for im in old.get("images", []) if im["id"] in {a["image_id"] for a in keep} and im["id"] not in have]
    annotations += keep
    for k, ann in enumerate(annotations, start = 1):
        ann["id"] = k
    coco = {"info": info, "licenses": [], "categories": coco_categories(dat.scheme),
            "images": sorted(images, key = lambda im: im["id"]), "annotations": annotations}
    write_json(coco_path(dat.wd + "/" + file), coco)
    return True

def load_label_records(dat):
    #Label scheme and label metadata of the folder; videos with labels but no COCO file yet get one
    #(their labels are recorded with source 'existing')
    dat.scheme = load_scheme(dat.wd)
    dat.label_meta = load_label_meta(dat.wd)
    dat.meta_dirty = set()
    if len(dat.labels):
        add_categories(dat, zip(dat.labels["label_col"], dat.labels["value"]))
        for video in sorted(set(dat.labels["vid"])):
            file = find_video_file(dat.wd, video)
            if file is not None and not os.path.exists(coco_path(dat.wd + "/" + file)) and write_video_coco(dat, video):
                print(f"{video}: COCO file made for its existing labels")

def set_labels(labels, video, frames, times, label_col, value):
    #Set the label of frames (value 0 removes the label). Returns the updated table.
    frames = np.atleast_1d(np.asarray(frames, dtype = int))
    keep = ~((labels["vid"] == video) & (labels["label_col"] == label_col) & labels["frame"].isin(frames))
    labels = labels[keep]
    if value != 0 and len(frames):
        new = pd.DataFrame({"vid": video, "frame": frames, "t_s": np.round(np.atleast_1d(times), 6),
                            "label_col": label_col, "value": int(value)})
        labels = pd.concat([labels, new], ignore_index = True) if len(labels) else new
    return labels.reset_index(drop = True)


def frame_runs(frames, values):
    #Split sorted frames into runs of consecutive frames with the same value.
    #Returns a list of (first position, last position) into the arrays.
    if len(frames) == 0:
        return []
    breaks = np.where((np.diff(frames) != 1) | (np.diff(values) != 0))[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [len(frames) - 1]))
    return list(zip(starts, ends))

def list_videos(wd):
    #Sorted list of the video files in a folder. When a clip is there as .avi and as .mp4/.mov (the older VANTAGE
    #converted the camera's AVI files), only the .avi (the original, with the camera's frame times) is used.
    files = [f for f in os.listdir(wd) if f.lower().endswith(VIDEO_EXTS)]
    avi_stems = {os.path.splitext(f)[0] for f in files if f.lower().endswith(".avi")}
    return sorted(f for f in files if f.lower().endswith(".avi") or os.path.splitext(f)[0] not in avi_stems)

def find_video_file(wd, name):
    #Find the video in the folder that matches 'name' - the exact file name first,
    #then the same name with any video extension (older OUT files may say .avi or .mp4)
    videos = list_videos(wd)
    name = os.path.basename(str(name))
    if name in videos:
        return name
    stem = os.path.splitext(name)[0]
    for v in videos:
        if os.path.splitext(v)[0] == stem:
            return v
    return None

def vt_row(dat, video_name):
    #Row number of a video in the video table (dat.vt: one row per video in the folder), matched on the name without extension
    #Returns None if the video is not listed
    if not hasattr(dat, "vt"):
        return None
    stem = os.path.splitext(os.path.basename(str(video_name)))[0]
    stems = [os.path.splitext(str(v))[0] for v in dat.vt["vid"]]
    if stem in stems:
        return stems.index(stem)
    return None

def row_at_time(dat, when):
    #Row in the data with the time closest to 'when'
    return (np.abs(dat.df.iloc[:,dat.time_col] - when)).argmin()

def disable_button(dat, name):
    #Disable a cheatsheet button if that window has been opened
    try:
        getattr(dat, name)['state'] = 'disabled'
    except (AttributeError, tk.TclError):
        pass

def ask_column(self, title, options, prompt = "Choose a column", initial = "Select column"):
    #Show a window with a drop-down list and wait for the user.
    #Returns the chosen option, or None if the window was closed without pressing Apply.
    options = [str(o) for o in options]
    wtemp = tk.Toplevel(self)
    wtemp.title(title)
    wtemp.geometry("600x400")
    wtemp.attributes('-topmost',True)
    choice = tk.StringVar(wtemp, value = initial)
    tk.Label(wtemp, text = prompt).grid(row=0, column=0)
    tk.OptionMenu(wtemp, choice, *options).grid(row=1, column =0)
    result = []
    def tapply():
        if choice.get() in options:
            result.append(choice.get())
            wtemp.destroy()
    tk.Button(wtemp,text = "Apply",command = tapply).grid(row = 2, column = 0)
    self.wait_window(wtemp)
    return result[0] if result else None

def format_time(ts):
    #Timestamp as text with milliseconds, e.g. 2022-01-07 11:33:48.120
    return ts.round("ms").strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

def ask_boris_codes(self, behaviours, defaults, summary, label_col):
    #Window to set the number used for each BORIS behaviour in the (numeric) label column.
    #behaviours: list of (name, kind, number of events). 0 = do not import that behaviour.
    #Returns {behaviour: code}, or None if cancelled.
    w = tk.Toplevel(self)
    w.title("Import BORIS labels")
    w.attributes('-topmost',True)
    result = []

    tk.Label(w, text = summary, justify = "left", wraplength = 560, padx = 10, pady = 10).pack(anchor = "w")
    tk.Label(w, text = f"Number for each behaviour in column '{label_col}' (0 = do not import).\n"
                       "START/STOP behaviours label the whole period; POINT behaviours label one point and are\n"
                       "written last, so they stay visible inside START/STOP periods.",
             justify = "left", padx = 10).pack(anchor = "w")

    table = tk.Frame(w, padx = 10, pady = 10)
    table.pack(anchor = "w")
    for col, heading in enumerate(("Behaviour", "Type", "Events", "Code")):
        tk.Label(table, text = heading, font = ("TkDefaultFont", 9, "bold")).grid(row = 0, column = col, sticky = "w", padx = 6)
    kind_text = {"state": "START/STOP", "point": "POINT", "mixed": "mixed"}
    entries = {}
    for r, (name, kind, n) in enumerate(behaviours, start = 1):
        tk.Label(table, text = name).grid(row = r, column = 0, sticky = "w", padx = 6)
        tk.Label(table, text = kind_text[kind]).grid(row = r, column = 1, sticky = "w", padx = 6)
        tk.Label(table, text = str(n)).grid(row = r, column = 2, sticky = "e", padx = 6)
        entry = tk.Entry(table, width = 6)
        entry.insert(0, str(defaults[name]))
        entry.grid(row = r, column = 3, padx = 6, pady = 1)
        entries[name] = entry

    def do_import():
        codes = {}
        for name, entry in entries.items():
            try:
                codes[name] = int(entry.get().strip())
                if codes[name] < 0:
                    raise ValueError
            except ValueError:
                messagebox.showwarning("Import BORIS labels", f"The code for '{name}' must be a whole number (0 or more)", parent = w)
                return
        used = [c for c in codes.values() if c > 0]
        if len(used) != len(set(used)):
            if not messagebox.askyesno("Import BORIS labels", "Some behaviours share the same code. Import anyway?", parent = w):
                return
        result.append(codes)
        w.destroy()

    buttons = tk.Frame(w, pady = 10)
    buttons.pack()
    tk.Button(buttons, text = "Import", width = 12, command = do_import).pack(side = "left", padx = 5)
    tk.Button(buttons, text = "Cancel", width = 12, command = w.destroy).pack(side = "left", padx = 5)

    w.grab_set()
    self.wait_window(w)
    return result[0] if result else None

def video_index_for(dat, path):
    #Frame index of a video: the saved one, otherwise built now with a progress window (Cancel stops it).
    #Returns None if the video cannot be read or the build was cancelled.
    index = load_index(path)
    if index is not None and has_frame_checks(path):
        return index
    if index is None and labelled_video_changed(path):
        showinfo(title = "Video changed", message = changed_video_message(path))
        return None
    try:
        root = dat.video_frame.winfo_toplevel()
    except (AttributeError, tk.TclError):
        root = None
    if root is None:
        return get_index(path)
    cancelled = []
    w = tk.Toplevel(root)
    w.title("Indexing video")
    w.geometry("400x150")
    w.attributes('-topmost',True)
    w.protocol("WM_DELETE_WINDOW", lambda: cancelled.append(True))
    tk.Label(w, text = "Reading the frames: timestamps, frame checks and squashed image" if index is None
             else "Adding the frame checks and squashed image").pack()
    tk.Label(w, text = "(only needed once per video)").pack()
    tk.Label(w, text = os.path.basename(path)).pack()
    pb = ttk.Progressbar(w, orient='horizontal', mode='determinate', length=350)
    pb.pack()
    tk.Button(w, text = "Cancel", command = lambda: cancelled.append(True)).pack()
    def progress(done, total):
        pb['value'] = min(done / total * 100, 100)
        root.update()
        return not cancelled
    index = get_index(path, progress)
    w.destroy()
    give_back_focus(root)
    if cancelled:
        print("Indexing cancelled")
    return index

def sampling_rate(times):
    #Sampling rate (Hz, whole number, at least 1) of the data from the typical time between rows: the median of
    #the positive time steps, so gaps in the data (and repeated times) do not change it (a mean would)
    steps = pd.Series(times).diff().dt.total_seconds()
    steps = steps[steps > 0]
    if len(steps) == 0:
        return 1
    return max(int(round(1 / steps.median())), 1)

def needs_index(video_path):
    #True if a video has no saved frame index, or one without the frame checks
    return load_index(video_path) is None or not has_frame_checks(video_path)

def index_videos(dat, paths, title = "Converting the project"):
    #Index all the videos in 'paths' that are not indexed yet, in one window that lists them and ticks them off
    #as they are done. Cancel stops at once (the video being read is started again next time). Videos already
    #indexed are skipped, so after a Cancel the next run picks up where this one stopped.
    #Returns True if all were done (a video that cannot be read or has changed is skipped), False if cancelled.
    todo = [p for p in paths if needs_index(p)]
    if not todo:
        return True
    try:
        root = dat.video_frame.winfo_toplevel()
    except (AttributeError, tk.TclError):
        root = None
    if root is None:
        for p in todo:
            get_index(p)
        return True
    cancelled = []
    w = tk.Toplevel(root)
    w.title(title)
    w.attributes('-topmost',True)
    w.protocol("WM_DELETE_WINDOW", lambda: cancelled.append(True))
    tk.Label(w, justify = "left", text = f"Reading the frames of {len(todo)} videos: timestamps, frame checks and squashed image."
             "\n(Only needed once per video. If you cancel, the next time continues where it stopped.)").pack(padx = 10, pady = 5, anchor = "w")
    box = tk.Frame(w)
    box.pack(fill = "both", expand = True, padx = 10)
    lb = tk.Listbox(box, width = 75, height = min(len(todo), 15), activestyle = "none")
    lb.pack(side = "left", fill = "both", expand = True)
    if len(todo) > 15:
        sb = tk.Scrollbar(box, orient = "vertical", command = lb.yview)
        sb.pack(side = "right", fill = "y")
        lb.configure(yscrollcommand = sb.set)
    names = [os.path.basename(p) for p in todo]
    def mark(k, sign, note = "", colour = "black"):
        lb.delete(k)
        lb.insert(k, f" {sign}  {names[k]}" + (f"   - {note}" if note else ""))
        lb.itemconfig(k, foreground = colour)
    for k in range(len(todo)):
        mark(k, " ", "", "grey")
    status = tk.Label(w, text = "")
    status.pack()
    pb = ttk.Progressbar(w, orient='horizontal', mode='determinate', length=450)
    pb.pack(padx = 10)
    tk.Button(w, text = "Cancel", width = 12, command = lambda: cancelled.append(True)).pack(pady = 5)
    def progress(done, total):
        pb['value'] = min(done / total * 100, 100)
        root.update()
        return not cancelled
    for k, path in enumerate(todo):
        if cancelled:
            break
        status.configure(text = f"Video {k + 1} of {len(todo)}")
        pb['value'] = 0
        mark(k, "\u25b6", "reading...", "blue")
        lb.see(k)
        root.update()
        if load_index(path) is None and labelled_video_changed(path):
            mark(k, "\u2717", "the video file has changed - not indexed (its labels are kept)", "red")
            continue
        t0 = time.time()
        index = get_index(path, progress)
        if cancelled:
            mark(k, " ", "cancelled", "grey")
            root.update()
            break
        if index is None:
            mark(k, "\u2717", "could not be read", "red")
        else:
            mark(k, "\u2713", f"{time.time() - t0:.0f} s", "green")
        root.update()
    w.destroy()
    give_back_focus(root)
    if cancelled:
        print("Indexing cancelled")
    return not cancelled

def conversion_cancelled(dat, paths):
    #Converting a project of the older VANTAGE was cancelled while indexing the videos: nothing else was changed.
    #The video directory is unset, so setting it again restarts the conversion (and indexing continues where it stopped).
    left = sum(needs_index(p) for p in paths)
    dat.wd = None
    dat.bwd_set = False
    dat.labels = None
    if hasattr(dat, "vt"):
        del dat.vt
    message = (f"Converting the project was cancelled: {left} of {len(paths)} videos are not indexed yet.\n\n"
               "Nothing else was changed (vt.csv and the OUT file are as they were), and the video directory is not set.\n\n"
               "To continue, set the video directory again (or restart VANTAGE and start over). "
               "The videos already indexed are kept, so the conversion continues where it stopped.")
    print("Conversion cancelled - " + message.replace(chr(10), " "))
    messagebox.showwarning(title = "Conversion incomplete", message = message)

def vt_is_set(dat, row):
    #True if the video in this row of the video table (dat.vt) has been synced
    if row is None:
        return False
    is_set = dat.vt.loc[row, "set"]
    return pd.notna(is_set) and int(is_set) == 1

def vt_start_confirmed(dat, row):
    #True if the camera start time of the video in this row of the video table has been confirmed
    if row is None or "start_source" not in dat.vt.columns:
        return False
    source = dat.vt.loc[row, "start_source"]
    return pd.notna(source) and str(source).strip() not in ("", "nan")

def camera_start(dat, video_name):
    #Confirmed time of the first frame of a video on the camera clock, or None
    row = vt_row(dat, video_name)
    if not vt_start_confirmed(dat, row):
        return None
    return dat.vt.loc[row, "Timestamp"]

def nearest_synced_offset(dat, row):
    #Offset (data clock - camera clock) of the nearest synced video in the folder: the closest one before
    #this row (as when stepping through the videos with Next), otherwise the closest one after it.
    #Synced videos with a confirmed start time are used first.
    #Returns (offset, video name), or (current offset, None) if no video has been synced.
    order = list(range(row - 1, -1, -1)) + list(range(row + 1, len(dat.vt)))
    for need_confirmed in (True, False):
        for r in order:
            if vt_is_set(dat, r) and (vt_start_confirmed(dat, r) or not need_confirmed):
                return dat.vt.loc[r, "vid_start_date"] - dat.vt.loc[r, "Timestamp"], dat.vt.loc[r, "vid"]
    return pd.Timedelta(dat.video_offset), None

def video_start(dat, video_name):
    #Start of a video on the data clock: the loaded video's start, its sync, or (not synced)
    #its confirmed camera start time plus the offset of the nearest synced video.
    #Returns None if it cannot be worked out (start time not confirmed yet).
    if dat.video_loaded and getattr(dat, "video_name", None) == video_name:
        return dat.vid_start_date
    if dat.video_only:
        return camera_start(dat, video_name)      #no data: every video is on its own camera clock
    row = vt_row(dat, video_name)
    if row is None:
        return None
    if vt_is_set(dat, row):
        return dat.vt.loc[row, "vid_start_date"]
    start = camera_start(dat, video_name)
    if start is None:
        return None
    offset, source = nearest_synced_offset(dat, row)
    return start + offset

def save_vt(dat, video_name = None):
    #Save the start time and sync of one video (or all videos) in the header of its _frames.csv
    if dat.view_only:
        print("View only mode - video start times and syncs not saved")
        return
    rows = range(len(dat.vt)) if video_name is None else [vt_row(dat, video_name)]
    for row in rows:
        if row is None:
            continue
        video = find_video_file(dat.wd, dat.vt.loc[row, "vid"])
        if video is not None:
            write_clip_info(dat.wd + "/" + video, clip_info_from_row(dat.vt, row))

def set_camera_start(dat, video_name, start, source):
    #Save the confirmed camera time of the first frame (in the video's _frames.csv). A synced video keeps its sync
    #(start on the data clock); only its offset to the camera clock is updated.
    row = vt_row(dat, video_name)
    if "start_source" not in dat.vt.columns:
        dat.vt["start_source"] = pd.Series([None] * len(dat.vt), dtype = object)
    dat.vt["start_source"] = dat.vt["start_source"].astype(object)
    #Microseconds are plenty; the column must hold them (pandas will not silently drop digits)
    start = pd.Timestamp(start).round("us")
    if pd.api.types.is_datetime64_any_dtype(dat.vt["Timestamp"]) and dat.vt["Timestamp"].dt.unit in ("s", "ms"):
        dat.vt["Timestamp"] = dat.vt["Timestamp"].dt.as_unit("us")
    dat.vt.loc[row, "Timestamp"] = start
    dat.vt.loc[row, "start_source"] = source
    if vt_is_set(dat, row):
        dat.vt.loc[row, "video_offset"] = (dat.vt.loc[row, "vid_start_date"] - start).total_seconds()
    save_vt(dat, video_name)
    print(f"{video_name}: first frame at {format_time(start)} (camera clock, {source})")

def _atoms(f, end):
    #Walk the boxes (atoms) of an MP4/MOV file between the current position and 'end'
    while f.tell() + 8 <= end:
        start = f.tell()
        size, kind = struct.unpack(">I4s", f.read(8))
        header_size = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            header_size = 16
        elif size == 0:
            size = end - start
        if size < header_size:
            return
        yield kind, start, size, header_size
        f.seek(start + size)

def read_header_creation_time(video_path):
    #Creation time stored in an MP4/MOV header (movie header 'mvhd', UTC), or None (e.g. AVI files)
    try:
        file_size = os.path.getsize(video_path)
        with open(video_path, "rb") as f:
            for kind, start, size, header_size in _atoms(f, file_size):
                if kind != b"moov":
                    continue
                f.seek(start + header_size)
                for kind2, start2, size2, header_size2 in _atoms(f, start + size):
                    if kind2 == b"mvhd":
                        f.seek(start2 + header_size2)
                        version = f.read(1)[0]
                        f.read(3) #flags
                        seconds = struct.unpack(">Q" if version == 1 else ">I", f.read(8 if version == 1 else 4))[0]
                        if seconds == 0:
                            return None
                        return pd.Timestamp(datetime(1904, 1, 1, tzinfo = timezone.utc) + timedelta(seconds = seconds))
                return None
    except (OSError, struct.error, IndexError, OverflowError) as e:
        print(f"Could not read the header of {video_path}: {e}")
    return None

def video_duration(path):
    #Length of a video in seconds: from its frame index if built, else from the header (rough)
    index = load_index(path)
    if index is not None:
        return index.duration
    cap = cv2.VideoCapture(path)
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n / fps if fps > 0 else None

def clip_number(video_name):
    #Clip number in a file name: the last number, e.g. "AC2104_HPM03 (10).avi" -> 10. None if there is none.
    numbers = re.findall(r"\d+", os.path.splitext(video_name)[0])
    return int(numbers[-1]) if numbers else None

def file_time_starts(dat, kind):
    #First-frame times of all videos in the folder from their files: kind "creation" (MP4/MOV header time,
    #else the file creation time) or "modified" (file modified time = end of the recording, minus the length).
    #Returns {video: (start or None, duration or None)}
    starts = {}
    for video in list_videos(dat.wd):
        path = dat.wd + "/" + video
        duration = video_duration(path)
        if kind == "creation":
            start = read_header_creation_time(path)
            if start is None:
                start = pd.to_datetime(os.path.getctime(path), unit = "s", utc = True)
        else:
            start = None if duration is None else \
                    pd.to_datetime(os.path.getmtime(path), unit = "s", utc = True) - pd.Timedelta(seconds = duration)
        starts[video] = (start, duration)
    return starts

def file_time_problem(dat, video_name, kind, starts):
    #Why a file-based start time of a video does not make sense (None if it does): the video must end
    #before the next one starts, and a creation time after the last change of the file means a copied file.
    start, duration = starts[video_name]
    if start is None:
        return "not available"
    if kind == "creation":
        modified = pd.to_datetime(os.path.getmtime(dat.wd + "/" + video_name), unit = "s", utc = True)
        if start > modified + pd.Timedelta(seconds = 2):
            return f"it is later than the file's modified time ({format_time(start)}) - the file was probably copied"
    videos = list(starts)
    i = videos.index(video_name)
    for a, b in ((i - 1, i), (i, i + 1)):
        if 0 <= a and b < len(videos):
            (start_a, dur_a), (start_b, _) = starts[videos[a]], starts[videos[b]]
            if start_a is not None and start_b is not None and dur_a is not None \
                    and (start_b - start_a).total_seconds() < dur_a - 2:
                return (f"{videos[a]} and {videos[b]} would start only {(start_b - start_a).total_seconds():.0f} s apart, "
                        f"but {videos[a]} is {dur_a:.0f} s long")
    return None

def clip_number_guess(dat, video_name, index):
    #Rough start from the nearest video with a confirmed start: its start plus its length for every clip
    #number in between (or, from a later video, back by this video's length per clip). Returns (start, note) or (None, None).
    videos = list_videos(dat.wd)
    i = videos.index(video_name)
    def clips_between(a, b, ia, ib):
        na, nb = clip_number(a), clip_number(b)
        return (nb - na) if (na is not None and nb is not None and nb > na) else (ib - ia)
    for j in range(i - 1, -1, -1):
        start = camera_start(dat, videos[j])
        duration = video_duration(dat.wd + "/" + videos[j])
        if start is not None and duration is not None:
            k = clips_between(videos[j], video_name, j, i)
            return (start + pd.Timedelta(seconds = k * duration),
                    f"Rough guess: start of {videos[j]} + {k} x its length ({duration/60:.1f} min) - CHECK IT against the time on the frame.")
    for j in range(i + 1, len(videos)):
        start = camera_start(dat, videos[j])
        if start is not None:
            k = clips_between(video_name, videos[j], i, j)
            return (start - pd.Timedelta(seconds = k * index.duration),
                    f"Rough guess: start of {videos[j]} - {k} x the length of this video ({index.duration/60:.1f} min) - CHECK IT against the time on the frame.")
    return None, None

def estimate_start(dat, video_name, path, index):
    #Estimate of the camera time of the first frame, tried in this order:
    #  1. the creation time (MP4/MOV header, else file creation time), if it makes sense
    #  2. the file modified time minus the video length (the camera finished writing at the last frame), if it makes sense
    #  3. a guess from a neighbouring video with a confirmed start, its length and the clip numbers
    #Returns (start or None, source, note for the user).
    notes = []
    for kind, text in (("creation", "the file creation time (as the first frame)"),
                       ("modified", "the file modified time minus the video length (the camera writes the file until the last frame)")):
        starts = file_time_starts(dat, kind)
        problem = file_time_problem(dat, video_name, kind, starts)
        if problem is None:
            return starts[video_name][0], kind, f"Estimate from {text} - check it against the time on the frame."
        notes.append(f"{kind} time: {problem}")
    start, note = clip_number_guess(dat, video_name, index)
    if start is not None:
        return start, "clip_number", note
    return None, None, "No estimate (" + "; ".join(notes) + "). Type the time shown on the frame."

def frame_photo(image, width):
    #A video frame (BGR) as a tkinter image, scaled to 'width' pixels
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height = int(image.shape[0] * width / image.shape[1])
    return ImageTk.PhotoImage(Image.fromarray(cv2.resize(image, (width, height))))

def ask_start_time(root, dat, video_name, path, index):
    #Window to enter the camera time of the first frame of a video (once per video). Shows the first
    #frame and pre-fills an estimate from the file times (see estimate_start).
    #Returns (start, source): the estimate's source if it was kept, "typed" if edited. None if cancelled.
    result = []
    w = tk.Toplevel(root)
    w.title("Video start time - " + video_name)
    w.attributes('-topmost', True)
    w.geometry("+20+0")
    cap = cv2.VideoCapture(path)
    s, first = seek_read(cap, index, 0)
    cap.release()

    tk.Label(w, justify = "left", padx = 10, pady = 6, text =
             "Enter the date and time of the FIRST frame of this video (shown below), on the camera clock (UTC).\n"
             "This is asked once per video. Syncing the video with the data is done afterwards (SYNC).").pack(anchor = "w")
    if s:
        #As large as fits on the screen with the text and buttons
        width = max(480, min(960, int((w.winfo_screenheight() - 300) * first.shape[1] / first.shape[0])))
        photo = frame_photo(first, width)
        tk.Label(w, image = photo).pack(padx = 10)
        w.photo = photo

    note = tk.Label(w, justify = "left", padx = 10, pady = 4, text = "", wraplength = 860)
    note.pack(anchor = "w")
    manual = tk.Frame(w, padx = 10, pady = 4)
    manual.pack(anchor = "w")
    tk.Label(manual, text = "First frame (camera clock, UTC):").pack(side = "left")
    entry_var = tk.StringVar(w)
    entry = tk.Entry(manual, width = 26, textvariable = entry_var)
    entry.pack(side = "left", padx = 5)
    tk.Label(manual, text = "YYYY-MM-DD HH:MM:SS.fff").pack(side = "left")
    estimate = [None, None]

    def fill_estimate():
        estimate[0], estimate[1], text = estimate_start(dat, video_name, path, index)
        note.configure(text = text)
        if estimate[0] is not None:
            entry_var.set(format_time(estimate[0]))
    fill_estimate()

    def confirm():
        text = entry_var.get().strip()
        try:
            chosen = pd.to_datetime(text, utc = True)
        except (ValueError, TypeError):
            chosen = pd.NaT
        if pd.isna(chosen):
            messagebox.showwarning("Video start time", f"'{text}' is not a valid time.\nUse the format YYYY-MM-DD HH:MM:SS.fff", parent = w)
            return
        if estimate[0] is not None and text == format_time(estimate[0]):
            result.append((estimate[0], estimate[1]))
        else:
            result.append((chosen, "typed"))
        w.destroy()

    buttons = tk.Frame(w, pady = 8)
    buttons.pack()
    tk.Button(buttons, text = "Confirm", width = 12, command = confirm).pack(side = "left", padx = 5)
    tk.Button(buttons, text = "Cancel", width = 12, command = w.destroy).pack(side = "left", padx = 5)
    entry.bind("<Return>", lambda event: confirm())
    entry.focus_set()
    w.grab_set()
    root.wait_window(w)
    give_back_focus(root)
    return result[0] if result else None

def show_frame_number(dat):
    #Move the trackbar (and its frame counter) to the frame shown. Its own callback ignores this
    #(same frame), so the frame is not read again - cheap enough to do on every frame, also during playback.
    try:
        if int(dat.tbar.get()) != dat.frame:
            dat.tbar.set(dat.frame)
    except (AttributeError, tk.TclError):
        pass

def give_back_focus(widget):
    #After a pop-up window closes, make the main window active again. Otherwise Windows may leave no
    #VANTAGE window active, and the mouse wheel (zoom on the plots) does nothing until the user clicks in it.
    try:
        top = widget.winfo_toplevel()
        top.lift()
        top.focus_force()
    except (AttributeError, tk.TclError):
        pass

def confirm_video_start(root, dat, video_name, path, index):
    #Make sure a video has a confirmed camera start time (asks the first time). Returns the start or None.
    start = camera_start(dat, video_name)
    if start is not None:
        return start
    row = vt_row(dat, video_name)
    if vt_is_set(dat, row) and not dat.video_only:
        #Synced (e.g. in an older vt.csv) but without a camera start: the sync places the video, nothing to ask
        return dat.vt.loc[row, "vid_start_date"]
    answer = ask_start_time(root, dat, video_name, path, index)
    if answer is None:
        return None
    set_camera_start(dat, video_name, *answer)
    return answer[0]

def frame_seconds(dat, frame, index = None):
    #Time of a frame from the start of the video, in seconds, from the frame index
    #(with the clock correction for Little Leonardo cameras)
    index = dat.vindex if index is None else index
    seconds = index.time_of(frame)
    if dat.cam_type.get() == "LL":
        seconds = seconds - (0.05359 + 0.0000145 * frame)
    return seconds

def frame_at_time(dat, when, index = None, start = None):
    #Frame of a video (the loaded one by default) shown at a time on the data clock
    index = dat.vindex if index is None else index
    start = dat.vid_start_date if start is None else start
    seconds = (when - start).total_seconds()
    frame = int(index.frame_at(seconds))
    if dat.cam_type.get() == "LL":
        frame = int(index.frame_at(seconds + 0.05359 + 0.0000145 * frame))
    return frame

def rows_at_times(dat, times):
    #Rows in the data closest to each time (data must be in time order). Times outside the
    #data range give -1. Uses a sorted search so it is fast on large files.
    data_times = dat.df.iloc[:,dat.time_col].values.astype("datetime64[ns]").astype(np.int64)
    t = pd.DatetimeIndex(times).tz_convert("UTC").tz_localize(None).values.astype("datetime64[ns]").astype(np.int64)
    pos = np.clip(np.searchsorted(data_times, t), 1, len(data_times) - 1)
    nearer_left = (t - data_times[pos - 1]) < (data_times[pos] - t)
    rows = np.where(nearer_left, pos - 1, pos)
    #Allow half a sample beyond the first/last row, anything further is outside the data
    half_step = np.median(np.diff(data_times[:1000])) / 2 if len(data_times) > 1 else 0
    outside = (t < data_times[0] - half_step) | (t > data_times[-1] + half_step)
    rows[outside] = -1
    return rows

def resolve_video_start(dat, video_name):
    #Set dat.vid_start_date (and dat.video_offset) for a video with a confirmed camera start (dat.cam_start):
    #from its sync if the video has been synced, otherwise its camera start plus the offset of the nearest synced video
    row = vt_row(dat, video_name)
    if dat.video_only:
        #No data loaded: the video is shown on its own camera clock (nothing is saved as a sync)
        dat.vid_date_set = 1
        dat.vid_start_date = dat.cam_start
        dat.video_offset = pd.Timedelta(0)
    elif vt_is_set(dat, row):
        dat.vid_date_set = 1
        dat.vid_start_date = dat.vt.loc[row, "vid_start_date"]
        dat.video_offset = dat.vid_start_date - dat.cam_start
    else:
        dat.vid_date_set = 0
        dat.video_offset, source = nearest_synced_offset(dat, row)
        dat.vid_start_date = dat.cam_start + dat.video_offset
        print(f"not synced - using the offset of {source or 'the current video'}")
    print(f"Video start date: {dat.vid_start_date}  (offset {dat.video_offset})")

def link_columns_as_object(dat):
    #The video link columns hold text ("NA", "", file names), numbers (frames) and times (vid_time).
    #pandas 3 does not allow mixing these in a text or number column, so keep them as general 'object' columns
    for col in ("vid", "frame", "vid_time"):
        if col in dat.df.columns and dat.df[col].dtype != object:
            dat.df[col] = dat.df[col].astype(object)

def write_video_link(dat, video_name, start, index):
    #Write the video name, frame number and video time to the data rows covered by a video
    link_columns_as_object(dat)
    rows = rows_at_times(dat, [start, start + pd.Timedelta(seconds = index.duration)])
    first = rows[0] if rows[0] >= 0 else 0
    last = rows[1] if rows[1] >= 0 else len(dat.df) - 1
    if last <= first:
        return
    times = dat.df.iloc[first:last, dat.time_col]
    seconds = (times - start).dt.total_seconds().values
    dat.df.iloc[first:last, dat.df.columns.get_loc("vid")] = video_name
    dat.df.iloc[first:last, dat.df.columns.get_loc("frame")] = index.frame_at(seconds)
    dat.df.iloc[first:last, dat.df.columns.get_loc("vid_time")] = times.dt.floor('s') - dat.video_offset

def apply_sync(dat):
    #Synchronise the current video with the data: the current video frame (dat.frame_date)
    #is matched to the selected data point (dat.IMU_date). The result is saved in the video's _frames.csv.
    #Labels are stored on the video frames, so they move with the new sync (rebuild_labels).
    dat.date_set = 1
    try:
        dat.btn_SYNC.configure(bg = 'green')
    except (AttributeError, tk.TclError):
        pass
    dat.bexported = False #Reset the PCE export flag
    print('synch video and IMU')

    video_name = dat.video_name
    print("video name: " + video_name)
    #Remove the video link written at the previous sync of this video
    link_columns_as_object(dat)
    v_rows = dat.df[dat.df['vid'] == video_name].index
    dat.df.loc[v_rows,["BEHAV"]] = 0
    dat.df.loc[v_rows,["vid","frame","vid_time"]] = ""
    print(f"Duration: {dat.vindex.duration}")

    offset_hold = dat.video_offset
    print("holding offset: " + str(offset_hold))
    new_offset = dat.IMU_date - dat.frame_date
    print("new offset: " + str(new_offset))
    print(f"Video start date: {dat.vid_start_date}")
    dat.vid_start_date = dat.vid_start_date + new_offset
    dat.frame_date = dat.frame_date + new_offset
    dat.video_offset = offset_hold + new_offset
    print(f"Corrected start date: {dat.vid_start_date}")

    #Save the result to the video-times table
    row = vt_row(dat, video_name)
    dat.vt.loc[row, "vid_start_date"] = dat.vid_start_date
    dat.vt.loc[row, "Timestamp"] = dat.vid_start_date - dat.video_offset
    dat.vt.loc[row, "video_offset"] = dat.video_offset.total_seconds()
    dat.vt.loc[row, "set"] = 1
    dat.vid_date_set = 1
    save_vt(dat, video_name)

    write_video_link(dat, video_name, dat.vid_start_date, dat.vindex)
    #Put the labels of this video at the new position
    rebuild_labels(dat)
    #The data times in the video's COCO file follow the sync
    if getattr(dat, "labels", None) is not None and (dat.labels["vid"] == video_name).any():
        write_video_coco(dat, video_name)

def preview_sync(dat, title, message):
    #Temporary sync (auto and manual dive sync): line the current video frame (dat.frame_date) up with the
    #selected data point (dat.IMU_date) on screen only. Nothing is saved: the video's _frames.csv, its labels and
    #the data link columns stay as they are, and the SYNC button stays red. The user fine-tunes (video frame +
    #middle click on the data) and presses SYNC to save the sync (apply_sync).
    shift = dat.IMU_date - dat.frame_date
    dat.vid_start_date = dat.vid_start_date + shift
    dat.video_offset = pd.Timedelta(dat.video_offset) + shift
    dat.frame_date = dat.frame_date + shift
    dat.vid_date_set = 0
    try:
        dat.btn_SYNC.configure(bg = 'red')
    except (AttributeError, tk.TclError):
        pass
    print(f"Temporary sync: video moved by {shift.total_seconds():+.2f} s (not saved - press SYNC to save)")
    #Dashed line on the matched point; the zoom plot centres on the frame shown (solid line)
    dat.select_point(dat.IMU_date)
    try:
        dat.redraw_zoom()
        dat.follow_frame(dat.frame_date)
    except AttributeError: #Nothing plotted yet
        pass
    showinfo(title = title, message = message + "\n\nThis is a temporary sync - it is not saved yet. Fine-tune it: "
             "move the video to a clear event, middle-click the matching point in the data, then press SYNC.")

def squash_dive_starts(img, fps, window = 10, min_gap = 20):
    #Dive starts in a squashed video image (BGR, one pixel column per frame). The camera image gets darker
    #(less red) when the bird dives. The red channel is smoothed over 'window' seconds, and the levels come from
    #this video's own range: a dive starts where the light falls into the lowest third, after it has been in the
    #highest third since the previous dive (for the first dive: anywhere above the lowest third), at least
    #'min_gap' seconds after the previous dive start. The start is moved back to where the steep fall began.
    #Returns (frames of the dive starts, note) - the note says why nothing was found.
    b, g, r = cv2.split(img)
    red = cv2.GaussianBlur(r, (11,11), 0)[-1, :].astype(float)
    val = pd.Series(red).rolling(max(int(round(fps*window)), 1), min_periods = 1).mean().values
    low, high = np.percentile(val, 2), np.percentile(val, 98)
    span = high - low
    if span < 20:
        return [], f"the light in the video hardly changes (red level {low:.0f}-{high:.0f})"
    low_th = low + span/3
    high_th = low + 2*span/3
    steep = -span/600                  #a steep fall in light (about -0.25 per frame for a range of 150)
    slope = np.diff(val, prepend = val[0])
    starts = []
    need = low_th                      #level the light must reach before the next dive can start
    armed = False
    last = None
    for i in range(len(val)):
        if val[i] > need:
            armed = True
        elif armed and val[i] < low_th and (last is None or i - last > fps*min_gap):
            j = i
            while j > 0 and slope[j] <= steep:
                j -= 1
            starts.append(j)
            last = i
            armed = False
            need = high_th
    return starts, f"{len(starts)} dive starts found (red level {low:.0f}-{high:.0f})"

def match_dive_gaps(video_s, data_s, max_diff = 3.0):
    #Where do the gaps between the video's dive starts (seconds into the video) fit the gaps between the dive
    #starts in the data (seconds)? Every run of consecutive data dives is scored by the mean difference of the gaps.
    #A match is accepted if it is within 'max_diff' seconds and clearly better (at most half) than the next best.
    #Returns {"ok", "j", "best", "second", "shift"}: video dive k = data dive j + k, and 'shift' is the data
    #time (seconds, same zero as data_s) of the video's frame 0, averaged over all matched dives.
    video_s = np.asarray(video_s, dtype = float)
    data_s = np.asarray(data_s, dtype = float)
    n = len(video_s)
    result = {"ok": False, "j": None, "best": None, "second": None, "shift": None}
    if n < 3 or len(data_s) < n:
        return result
    vg = np.diff(video_s)
    tg = np.diff(data_s)
    scores = np.array([np.mean(np.abs(tg[j:j + n - 1] - vg)) for j in range(len(data_s) - n + 1)])
    order = np.argsort(scores)
    j = int(order[0])
    result["j"] = j
    result["best"] = float(scores[j])
    result["second"] = float(scores[order[1]]) if len(order) > 1 else None
    result["shift"] = float(np.mean(data_s[j:j + n] - video_s))
    result["ok"] = result["best"] <= max_diff and (result["second"] is None or result["second"] >= 2*result["best"]) \
                   and not (result["second"] is not None and result["second"] == 0)
    return result

#############################################
# Video-only labelling (no TS data loaded)  #
#############################################
#Labels are saved on the video frames, so videos can be labelled without TS data. When a video is loaded
#and no data is, VANTAGE makes placeholder data that covers every video in the folder (on the camera
#clock, from each video's confirmed start time): rows at one rate inside each video, with the frame
#checks (brightness and motion, scaled 0-1) to plot. The placeholder is never saved; loading TS data
#replaces it. Syncs are not possible (or needed) in this mode.
VIDEO_ONLY_COLUMNS = ["brightness", "motion"]

def needs_real_data(dat, title):
    #False (with a message) if the data shown is the video-only placeholder
    if dat.video_only:
        showinfo(title = title, message = "This needs TS data - only videos are loaded (video-only mode).\n\nLoad the data first (File - Load csv...).")
        return False
    return True

def placeholder_data(clips, label_col):
    #Placeholder data for video-only labelling. clips: list of (video, camera start, index, frame table).
    #Returns (data, rate in Hz).
    rate = max(int(round(max(index.nominal_fps for _, _, index, _ in clips))), 1)
    parts = []
    for video, start, index, table in sorted(clips, key = lambda c: c[1]):
        seconds = np.arange(int(np.ceil(index.duration * rate))) / rate
        frames = index.frame_at(seconds)
        part = pd.DataFrame({"Timestamp": start + pd.to_timedelta(seconds, unit = "s")})
        for col in VIDEO_ONLY_COLUMNS:
            part[col] = table[col].values[frames] if table is not None and col in table.columns and len(table) == index.n_frames else np.nan
        parts.append(part)
        #An empty row just after the video, so the plot does not join the videos across the gap
        parts.append(pd.DataFrame({"Timestamp": [start + pd.Timedelta(seconds = index.duration)]}))
    df = pd.concat(parts, ignore_index = True)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc = True).dt.as_unit("ns")
    df = df.sort_values("Timestamp", kind = "stable").drop_duplicates("Timestamp").reset_index(drop = True)
    #Scale to 0-1 so they sit on the same axis as the labels
    df["brightness"] = df["brightness"] / 255.0
    top = np.nanpercentile(df["motion"], 99) if df["motion"].notna().any() else 0
    df["motion"] = (df["motion"] / top).clip(upper = 1) if top > 0 else df["motion"]
    df[label_col] = 0
    for col, default in (("vid", "NA"), ("frame", "NA"), ("vid_time", "NA"), ("cfilter", 0), ("BEHAV", 0)):
        df[col] = default
    return df, rate

def start_video_only(root, dat):
    #Make the placeholder data for video-only labelling. Every video in the folder is indexed and its start
    #time confirmed (if not done yet); videos without a confirmed start are left out.
    #Returns True if the placeholder data is ready.
    clips, skipped = [], []
    for video in list_videos(dat.wd):
        path = dat.wd + "/" + video
        index = video_index_for(dat, path)
        start = None if index is None or index.n_frames == 0 else confirm_video_start(root, dat, video, path, index)
        if start is None:
            skipped.append(video)
            continue
        clips.append((video, pd.Timestamp(start), index, read_frame_table(path)))
    if not clips:
        showinfo(title = "Video only", message = "No video could be used (each video needs a confirmed start time).")
        return False
    dat.df, dat.frequency = placeholder_data(clips, dat.current_label_col)
    dat.video_only = True
    dat.video_only_videos = [c[0] for c in clips]
    dat.time_col_string = "Timestamp"
    dat.time_col = 0
    dat.nrow = len(dat.df)
    dat.all_label_col = [dat.current_label_col]
    link_columns_as_object(dat)
    dat.col_names = dat.df.columns
    dat.p_cols = [dat.df.columns.get_loc(c) for c in VIDEO_ONLY_COLUMNS + [dat.current_label_col]]
    dat.df_loaded = True
    dat.date_set = 1
    dat.IMU_date = dat.df.iloc[0, dat.time_col]
    dat.sub_min, dat.sub_max = 0, min(1000, dat.nrow - 1)
    print(f"Video only: placeholder data for {len(clips)} videos, {dat.nrow} rows at {dat.frequency} Hz")
    dat.labels = None
    sync_labels_with_data(dat)
    Menu_functions_PLOT.plot_dat(root, dat)
    try:
        root.title(root.title().split(" - video only")[0] + " - video only (no TS data)")
    except (AttributeError, tk.TclError):
        pass
    if skipped:
        showinfo(title = "Video only", message = "These videos are left out (no confirmed start time):\n\n" + "\n".join(skipped)
                 + "\n\nConfirm their start times (Video - Confirm video start times...) to add them.")
    return True

def end_video_only(dat, root = None):
    #Leave video-only mode before real data is loaded (the placeholder data is dropped)
    if not dat.video_only:
        return
    dat.video_only = False
    dat.video_only_videos = []
    dat.df_loaded = False
    dat.all_label_col = [dat.current_label_col]
    dat.p_cols = [2, 3, 4]
    dat.date_set = 1 if hasattr(dat, "vt") and (dat.vt["set"] == 1).any() else 0
    if root is not None:
        try:
            root.title(root.title().split(" - video only")[0])
        except (AttributeError, tk.TclError):
            pass

#############################################
# Frame labels                              #
#############################################
def rebuild_labels(dat, label_cols = None):
    #Fill the label columns of the data from the frame labels (dat.labels) and the video sync.
    #A single labelled frame labels the nearest data row; consecutive frames with the same
    #label label every data row between them.
    #Returns the number of labels that could not be placed (video not found / outside the data).
    if not dat.df_loaded or getattr(dat, "labels", None) is None:
        return 0
    labels = dat.labels
    if label_cols is None:
        label_cols = list(dict.fromkeys(list(dat.all_label_col) + sorted(labels["label_col"].unique())))
    for col in label_cols:
        dat.df[col] = 0
        if col not in dat.all_label_col:
            dat.all_label_col.append(col)

    labels = labels[labels["label_col"].isin(label_cols)]
    n_missed = 0
    for video, g in labels.groupby("vid"):
        start = video_start(dat, video)
        if start is None:
            n_missed += len(g)
            continue
        for col, gc in g.groupby("label_col"):
            gc = gc.sort_values("frame")
            frames = gc["frame"].values
            values = gc["value"].values
            seconds = gc["t_s"].values
            if dat.cam_type.get() == "LL":
                seconds = seconds - (0.05359 + 0.0000145 * frames)
            rows = rows_at_times(dat, start + pd.to_timedelta(seconds, unit = 's'))
            col_idx = dat.df.columns.get_loc(col)
            for a, b in frame_runs(frames, values):
                run_rows = rows[a:b+1]
                inside = run_rows[run_rows >= 0]
                n_missed += int((run_rows < 0).sum())
                if len(inside):
                    dat.df.iloc[inside.min():inside.max()+1, col_idx] = int(values[a])
    if n_missed:
        print(f"{n_missed} frame labels are not shown on the data (video not in the folder or outside the data)")
    refresh_frame_metrics(dat)      #the frame metrics are placed the same way
    return n_missed

#Frame metrics: the frame checks of the video frame shown at each data row's time, as data columns (plotted
#with the data - scaled 0-1 in the plots - and written to the OUT file). The colours are the mean colour of the
#frame (the squashed image).
FRAME_METRICS = {"vid_brightness": "brightness", "vid_contrast": "contrast", "vid_sharpness": "sharpness", "vid_motion": "motion",
                 "vid_blue": "squash_b", "vid_green": "squash_g", "vid_red": "squash_r"}
OUT_STANDARD_COLUMNS = ["vid", "frame", "vid_time", "cfilter", "BEHAV"] + list(FRAME_METRICS)
Data_Frame.scaled_plot_cols = tuple(FRAME_METRICS)      #plotted scaled 0-1 (see Data_Frame.plot_columns)

def frame_metric_values(dat, path):
    #(frame index, frame check values in FRAME_METRICS order) of a video, or None if it has no index or frame checks.
    #Kept in memory until the video's _frames.csv changes, so the metrics can be refreshed quickly after a sync.
    try:
        st = os.stat(index_path(path))
    except OSError:
        return None
    key = (st.st_mtime_ns, st.st_size)
    cache = dat.__dict__.setdefault("metric_cache", {})
    hit = cache.get(path)
    if hit is not None and hit[0] == key:
        return hit[1]
    value = None
    index = load_index(path) if os.path.exists(path) else None
    table = read_frame_table(path) if index is not None else None
    if table is not None and len(table) and all(c in table.columns for c in FRAME_METRICS.values()):
        value = (index, table[list(FRAME_METRICS.values())].apply(pd.to_numeric, errors = "coerce").values.astype(float))
    cache[path] = (key, value)
    return value

def add_frame_metrics(dat):
    #Fill the frame metric columns (FRAME_METRICS) of the data: every data row a video covers gets the values of
    #the frame shown at its time (placed like the labels: the video's sync, or the nearest sync). Rows no video
    #covers are left empty. Returns the videos that could not be used (no start time, no index or no frame checks).
    if getattr(dat, "video_only", False):
        return []         #the placeholder data has its own brightness and motion
    values = np.full((len(dat.df), len(FRAME_METRICS)), np.nan)
    skipped = []
    if dat.wd is not None and hasattr(dat, "vt"):
        data_times = dat.df.iloc[:, dat.time_col]
        for video in dat.vt["vid"]:
            path = dat.wd + "/" + str(video)
            start = video_start(dat, video)
            found = frame_metric_values(dat, path)
            if start is None or found is None:
                skipped.append(video)
                continue
            index, checks = found
            #(in the data's time unit: a start from a sync can have more decimals than the data times)
            unit = data_times.dt.unit
            first = int(data_times.searchsorted(pd.Timestamp(start).as_unit(unit, round_ok = True)))
            last = int(data_times.searchsorted((start + pd.Timedelta(seconds = index.duration)).as_unit(unit, round_ok = True)))
            if last <= first:
                continue           #the video is outside the data
            seconds = (data_times.iloc[first:last] - start).dt.total_seconds().values
            frames = np.minimum(index.frame_at(seconds), len(checks) - 1)
            values[first:last] = checks[frames]
    #Plot range of each metric: 0.5-99.5 % of its values, so a few extreme frames do not flatten the line
    dat.plot_ranges = {}
    for j, col in enumerate(FRAME_METRICS):
        dat.df[col] = values[:, j]
        v = values[:, j][~np.isnan(values[:, j])]
        if len(v):
            lo, hi = np.percentile(v, [0.5, 99.5])
            dat.plot_ranges[col] = (lo, hi) if hi > lo else (v.min(), v.max())
    return skipped

def refresh_frame_metrics(dat):
    #Keep the frame metric columns in step with the syncs (called whenever the labels are placed on the data)
    if not dat.df_loaded or getattr(dat, "video_only", False) or dat.wd is None or not hasattr(dat, "vt"):
        return
    skipped = add_frame_metrics(dat)
    if skipped:
        print(f"Frame metrics: {len(skipped)} videos not shown yet (no start time or not indexed yet)")

def out_label_columns(out):
    #Label columns of an OUT file (all columns except the video link columns)
    return [col for col in out.columns if col not in OUT_STANDARD_COLUMNS]

def old_link_span(dat, out, video_name, index):
    #Start of a video on the data clock, worked out from the video link an older VANTAGE saved in the OUT file
    #('vid' and 'frame' of every data row the video covered): a straight line through (row time, frame) gives the
    #video's start and frame rate. Returns the start, or None if the OUT file has no usable link for the video.
    names = out["vid"].astype(object).where(out["vid"].notna(), "").astype(str)     #no link: ""
    match = {n: n not in ("NA", "", "nan", "None") and find_video_file(dat.wd, n) == video_name for n in names.unique()}
    rows = np.flatnonzero(names.map(match).values)
    if len(rows) < 2:
        return None
    frames = pd.to_numeric(out["frame"].iloc[rows], errors = "coerce").values
    ok = ~np.isnan(frames)
    rows, frames = rows[ok], frames[ok]
    if len(rows) < 2 or frames.max() == frames.min():
        return None
    times = dat.df.iloc[rows, dat.time_col]
    t0 = times.iloc[0]
    seconds = (times - t0).dt.total_seconds().values
    rate, first = np.polyfit(seconds, frames, 1)       #frames = first + rate * seconds
    if rate <= 0:
        return None
    return t0 - pd.Timedelta(seconds = first / rate)

def row_labels_to_frames(dat, out):
    #Labels saved on the data rows (an OUT file of an older VANTAGE; one row per data row) as frame labels.
    #Every labelled row goes to the frame shown at its time: from the video's sync, or - for a video that is not
    #synced - from the video link saved in the OUT file. Returns (frame labels, number of labelled rows that no
    #video covers, videos placed with the old link).
    spans, from_link = [], []
    for row in range(len(dat.vt)):
        video = find_video_file(dat.wd, dat.vt.loc[row, "vid"])
        if video is None:
            continue
        index = video_index_for(dat, dat.wd + "/" + video)
        if index is None:
            continue
        if vt_is_set(dat, row):
            start = dat.vt.loc[row, "vid_start_date"]
        elif "vid" in out.columns and "frame" in out.columns:
            start = old_link_span(dat, out, video, index)
            if start is None:
                continue
            from_link.append(video)
        else:
            continue
        spans.append((video, start, start + pd.Timedelta(seconds = index.duration), index))

    parts = []
    unmatched = []          #data rows with a label that no video covers
    for col in out_label_columns(out):
        values = pd.to_numeric(out[col], errors = 'coerce').fillna(0).astype(int)
        labelled = np.flatnonzero(values.values != 0)
        if len(labelled) == 0:
            continue
        times = dat.df.iloc[labelled, dat.time_col]
        matched = np.zeros(len(labelled), dtype = bool)
        for video, start, end, index in spans:
            inside = ((times >= start) & (times < end)).values & ~matched
            if not inside.any():
                continue
            matched |= inside
            rows = labelled[inside]
            row_values = values.values[rows]
            frames = index.frame_at((times[inside] - start).dt.total_seconds().values)
            #A run of consecutive labelled rows with the same value labels every frame from its first
            #to its last frame (frames shorter than the time between data rows fall between rows)
            for a, b in frame_runs(rows, row_values):
                run_frames = np.arange(frames[a], frames[b] + 1)
                parts.append(pd.DataFrame({"vid": video, "frame": run_frames, "t_s": np.round(index.times[run_frames], 6),
                                           "label_col": col, "value": int(row_values[a])}))
        unmatched.extend(labelled[~matched])
    if parts:
        #Several data rows can fall on one frame - keep one label per frame
        labels = pd.concat(parts, ignore_index = True).drop_duplicates(["vid", "frame", "label_col"], keep = "last")
    else:
        labels = empty_labels()
    return labels.reset_index(drop = True)[LABEL_COLUMNS], np.unique(np.asarray(unmatched, dtype = int)), from_link

def label_conflicts(existing, new):
    #Frames that already hold a different label in the same column: a table (vid, label_col, frame, value, new_value)
    m = new.merge(existing, on = ["vid", "frame", "label_col"], suffixes = ("_new", ""))
    m = m[(m["value"] != 0) & (m["value"] != m["value_new"])]
    return m.rename(columns = {"value_new": "new_value"})[["vid", "label_col", "frame", "value", "new_value"]]

def conflict_message(conflicts):
    lines = [f"{len(conflicts)} frames already hold a different label. Nothing was imported or changed.", ""]
    for (video, col), g in conflicts.groupby(["vid", "label_col"]):
        shown = ", ".join(f"{int(r.frame)} ({int(r.value)} vs {int(r.new_value)})" for r in g.head(5).itertuples())
        more = f" and {len(g) - 5} more" if len(g) > 5 else ""
        lines.append(f"{video}, column {col}: frames {shown}{more}")
    lines += ["", "(frame (label now vs label in the OUT file))"]
    return "\n".join(lines)

def retire_old_file(path):
    #Rename a converted file of the older VANTAGE so it is never read (or converted) again:
    #vt.csv -> vt_old.csv, <data>_OUT.csv -> <data>_OUT_old.csv (a number is added if that name is taken)
    base = os.path.splitext(path)[0]
    new = base + "_old.csv"
    n = 2
    while os.path.exists(new):
        new = f"{base}_old_{n}.csv"
        n += 1
    os.replace(path, new)
    return new

OLD_PROJECT_DECLINED = ("The files were not changed.\n\n"
                        "This version of VANTAGE keeps start times, syncs and labels with each video (in its _frames.csv). "
                        "To keep working on this project in the old format, open it with the older version of VANTAGE.")

def ask_convert_old_project(files):
    #Ask before converting a project of the older VANTAGE. Returns True if the user agrees.
    names = "\n".join("  " + os.path.basename(f) for f in files)
    return tk.messagebox.askyesno("Project from an older VANTAGE",
        "This project was made with an older version of VANTAGE:\n\n" + names + "\n\n"
        "Convert it to this version?\n\n"
        "- Start times and syncs (vt.csv) are copied into each video's _frames.csv\n"
        "- Labels on the data rows (OUT file) are moved onto the video frames\n"
        "- The old files are kept, renamed with _old (vt_old.csv, ..._OUT_old.csv)\n\n"
        "No: nothing is changed (use the older VANTAGE for this project).")

def has_old_out_labels(dat):
    #True if the loaded OUT file is one of the older VANTAGE with labels on the data rows that are not converted yet
    return bool(getattr(dat, "old_out_labels", False))

def label_summary(labels):
    lines = []
    for (video, col), g in labels.groupby(["vid", "label_col"]):
        lines.append(f"{video}, column {col}: {len(g)} frames")
    return "\n".join(lines)

def convert_out_labels(dat, out, out_path):
    #Move the row labels of an OUT file onto the video frames (added to dat.labels and saved in the _frames.csv
    #files), then rename the OUT file so it is not converted again. A label on a frame that already holds a
    #different label is a conflict: nothing is changed. Returns (done, message).
    new, unmatched, from_link = row_labels_to_frames(dat, out)
    existing = dat.labels if getattr(dat, "labels", None) is not None else empty_labels()
    conflicts = label_conflicts(existing, new)
    if len(conflicts):
        return False, conflict_message(conflicts)
    merged = pd.concat([existing, new], ignore_index = True).drop_duplicates(["vid", "frame", "label_col"], keep = "first")
    dat.labels = merged.reset_index(drop = True)[LABEL_COLUMNS]
    #Metadata of the converted labels (labels that were already there keep theirs)
    had = set(zip(existing["vid"], existing["frame"].astype(int), existing["label_col"]))
    for (video, col, value), group in new.groupby(["vid", "label_col", "value"]):
        frames = [f for f in group["frame"].astype(int) if (video, f, col) not in had]
        note_labels(dat, video, frames, col, value, f"OUT file: {os.path.basename(out_path)}")
    add_categories(dat, zip(new["label_col"], new["value"]))
    message = f"Labels from {os.path.basename(out_path)} are now saved on the video frames (in each video's _frames.csv)."
    message += ("\n\n" + label_summary(new)) if len(new) else "\n\nNo labels were found on rows covered by a video."
    if from_link:
        message += "\n\nPlaced with the video link saved in the OUT file (these videos are not synced): " + ", ".join(from_link)
    if len(unmatched):
        #Videos the older VANTAGE linked these rows to (OUT 'vid' column) that are not in the video folder
        linked = out["vid"].iloc[unmatched].astype(object) if "vid" in out.columns else pd.Series([], dtype = object)
        linked = linked.where(linked.notna(), "").astype(str)          #no link: ""
        missing = linked[~linked.isin(["NA", "", "nan", "None"]) & linked.map(lambda n: find_video_file(dat.wd, n) is None)]
        message += f"\n\n{len(unmatched)} labelled data rows could not be converted:"
        if len(missing):
            counts = missing.value_counts().sort_index()
            message += f"\n- {len(missing)} are on videos that are not in the video folder: " + ", ".join(f"{os.path.splitext(v)[0]} ({n})" for v, n in counts.items())
        if len(unmatched) - len(missing):
            message += f"\n- {len(unmatched) - len(missing)} are not covered by a synced video"
        message += "\nThey stay in the old OUT file; add the videos and use Annotate - Import labels from OUT file... to convert them later."
    if dat.view_only:
        message += "\n\nView only mode - nothing was saved."
    else:
        save_frame_labels(dat)
        for col in new["label_col"].unique():
            if col not in dat.all_label_col:
                dat.all_label_col.append(col)
        if out_path and os.path.exists(out_path):
            renamed = retire_old_file(out_path)
            message += f"\n\nThe old OUT file was kept, renamed {os.path.basename(renamed)}."
    return True, message

def sync_labels_with_data(dat, agreed = False):
    #Once both the data and the video directory are loaded: read the frame labels from the videos'
    #_frames.csv files (converting the old row labels of this project once),
    #then fill the label columns of the data from them.
    if not dat.df_loaded or dat.wd is None or not hasattr(dat, "vt"):
        return
    dat.labels = load_frame_labels(dat.wd)
    dat.labels_saved = dat.labels.copy()
    print(f"{len(dat.labels)} frame labels loaded")
    load_label_records(dat)
    #An OUT file of an older VANTAGE (labels on the data rows): converted only if the user agrees, then renamed
    pre, ext = os.path.splitext(dat.filename)
    out_path = pre + "_OUT.csv"
    if has_old_out_labels(dat) and len(dat.labels) == 0 and os.path.exists(out_path):
        if dat.view_only:
            agreed = True      #view only: the labels are only placed in memory, nothing is written or renamed
        elif not agreed:
            agreed = ask_convert_old_project([out_path])
        if not agreed:
            showinfo(title = "Project not converted", message = OLD_PROJECT_DECLINED)
            return False
        paths = [dat.wd + "/" + v for v in list_videos(dat.wd)]
        if not index_videos(dat, paths):
            conversion_cancelled(dat, paths)
            return False
        out = dat.df[[c for c in dat.all_label_col + OUT_STANDARD_COLUMNS if c in dat.df.columns]]
        done, message = convert_out_labels(dat, out, out_path)
        print(message)
        showinfo(title = "Labels converted" if done else "Labels not converted", message = message)
        if done:
            dat.old_out_labels = False
    rebuild_labels(dat)
    try:
        dat.redraw_zoom()
    except AttributeError: #Nothing plotted yet
        pass
    return True

#############################################
# Sessions                                  #
#############################################
#A session file (JSON) keeps the working state: the data file, the video directory, the analysis steps run on
#the data (replayed when the session is loaded), the plot columns and window, the label columns, and the
#video and frame that were open. Labels, syncs and start times are already kept in the video folder.
SESSION_SUFFIX = "_session.json"
RECENT_SESSIONS = 5

def user_settings():
    saved = read_json(USER_FILE) if os.path.exists(USER_FILE) else None
    return saved if isinstance(saved, dict) else {}

def save_user_setting(key, value):
    settings = user_settings()
    settings[key] = value
    try:
        write_json(USER_FILE, settings)
    except OSError as e:
        print(f"Could not save the user settings: {e}")

def recent_sessions():
    return [f for f in user_settings().get("recent_sessions", []) if isinstance(f, str)]

def add_recent_session(path):
    path = os.path.abspath(path).replace("\\", "/")
    recent = [path] + [f for f in recent_sessions() if os.path.abspath(f).replace("\\", "/") != path]
    save_user_setting("recent_sessions", recent[:RECENT_SESSIONS])

def record_session_step(dat, step):
    #An analysis step run on the data (a later run of the same step replaces it)
    steps = [st for st in getattr(dat, "session_steps", []) if st.get("step") != step["step"]]
    dat.session_steps = steps + [step]

def session_state(dat):
    #The session as a dict (saved as JSON)
    state = {"vantage_version": VANTAGE_VERSION, "saved": datetime.now(timezone.utc).isoformat(timespec = "seconds"),
             "data_file": None, "video_dir": dat.wd, "video_only": bool(getattr(dat, "video_only", False)),
             "time_col": getattr(dat, "time_col_string", None),
             "label_col": dat.current_label_col, "label_cols": list(getattr(dat, "all_label_col", [])),
             "annotate_selection": bool(dat.annotate_selection.get()),
             "steps": list(getattr(dat, "session_steps", [])),
             "plot_cols": [], "window": None, "video": None, "frame": None}
    if dat.df_loaded and not state["video_only"]:
        state["data_file"] = os.path.abspath(dat.filename).replace("\\", "/")
    if dat.df_loaded:
        cols = list(dat.df.columns)
        state["plot_cols"] = [cols[c] for c in dat.p_cols if 0 <= c < len(cols)]
        state["window"] = [int(dat.sub_min), int(dat.sub_max)]
    if dat.video_loaded and getattr(dat, "video_name", None):
        state["video"] = dat.video_name
        state["frame"] = int(dat.frame)
    return state

def default_session_file(dat):
    if getattr(dat, "session_file", None):
        return dat.session_file
    if dat.df_loaded and not getattr(dat, "video_only", False):
        return os.path.splitext(dat.filename)[0] + SESSION_SUFFIX
    if dat.wd:
        return dat.wd + "/VANTAGE" + SESSION_SUFFIX
    return None

def save_session(root, dat, path = None):
    #Save the session (asks where if 'path' is not given). Returns the file, or None.
    if not dat.df_loaded and dat.wd is None:
        showinfo(title = "Save session", message = "There is nothing to save yet (load data or set the video directory first)")
        return None
    if path is None:
        default = default_session_file(dat)
        path = fd.asksaveasfilename(title = "Save session", defaultextension = ".json",
                                    initialdir = os.path.dirname(default) if default else None,
                                    initialfile = os.path.basename(default) if default else "VANTAGE" + SESSION_SUFFIX,
                                    filetypes = (("VANTAGE session", "*.json"), ("All files", "*.*")))
        if not path:
            return None
    write_json(path, session_state(dat))
    dat.session_file = path
    add_recent_session(path)
    print("Session saved: " + path)
    return path

def locate(path, session_path, what, folder = False):
    #A file or folder of a session: where it was, else next to the session file (moved together), else asked
    if path and (os.path.isdir(path) if folder else os.path.isfile(path)):
        return path
    if path:
        here = os.path.join(os.path.dirname(session_path), os.path.basename(path.rstrip("/"))).replace("\\", "/")
        if os.path.isdir(here) if folder else os.path.isfile(here):
            print(f"{what} found next to the session file: {here}")
            return here
    if not path:
        return None
    showinfo(title = "Load session", message = f"The {what.lower()} of this session was not found:\n{path}\n\nPlease show where it is now.")
    if folder:
        new = fd.askdirectory(title = f"Where is the {what.lower()} now?")
    else:
        new = fd.askopenfilename(title = f"Where is the {what.lower()} now?", initialfile = os.path.basename(path),
                                 filetypes = (("csv files", "*.csv"), ("All files", "*.*")))
    return new or None

def session_progress(root, tasks):
    #Checklist window of the session steps: returns (tick(k, ok), cancelled(), close())
    cancelled = []
    w = tk.Toplevel(root)
    w.title("Loading session")
    w.attributes('-topmost', True)
    w.protocol("WM_DELETE_WINDOW", lambda: cancelled.append(True))
    lb = tk.Listbox(w, width = 55, height = len(tasks))
    for t in tasks:
        lb.insert("end", "   " + t)
    lb.pack(padx = 10, pady = 5)
    tk.Button(w, text = "Cancel", command = lambda: cancelled.append(True)).pack(pady = 5)
    root.update()
    def tick(k, ok = True):
        if w.winfo_exists():
            lb.delete(k)
            lb.insert(k, ("\u2713  " if ok else "\u2717  ") + tasks[k])
            lb.itemconfig(k, foreground = "green" if ok else "red")
            root.update()
    def close():
        if w.winfo_exists():
            w.destroy()
    return tick, (lambda: bool(cancelled)), close

def load_session(root, dat, path = None):
    #Load a session: data, video directory, analysis steps, plots, label columns, video and frame
    if path is None:
        path = fd.askopenfilename(title = "Load session", filetypes = (("VANTAGE session", "*.json"), ("All files", "*.*")))
        if not path:
            return False
    session = read_json(path) if os.path.exists(path) else None
    if not isinstance(session, dict) or "video_dir" not in session:
        showinfo(title = "Load session", message = f"This is not a VANTAGE session file:\n{path}")
        return False
    #Work already open is replaced: unsaved labels are saved first if wanted
    if dat.df_loaded or dat.wd is not None:
        if getattr(dat, "bexported", True) is False and not dat.view_only:
            answer = messagebox.askyesnocancel("Load session", "New labels aren't saved. Save them before loading the session?")
            if answer is None:
                return False
            if answer:
                Menu_functions_EXPORT.export_events(root, dat)
        if getattr(dat, "video_loaded", False):
            try:
                dat.vid.release()
            except AttributeError:
                pass
            dat.video_loaded = False
    data_file = None if session.get("video_only") else locate(session.get("data_file"), path, "Data file")
    video_dir = locate(session.get("video_dir"), path, "Video directory", folder = True)
    if session.get("data_file") and not session.get("video_only") and data_file is None:
        print("Session not loaded - data file not found")
        return False
    tasks = []
    if data_file:
        tasks.append("Load data: " + os.path.basename(data_file))
    if video_dir:
        tasks.append("Video directory: " + os.path.basename(video_dir.rstrip("/")))
    names = {"acc_metrics": "Calculate ACC metrics", "find_dives": "Find dives"}
    steps = [st for st in session.get("steps", []) if st.get("step") in names] if data_file else []
    tasks += [names[st["step"]] for st in steps]
    if session.get("video") and video_dir:
        tasks.append(f"Open video: {session['video']} (frame {session.get('frame') or 0})")
    tick, cancelled, close = session_progress(root, tasks)
    k = 0
    def stop(message):
        close()
        print(message)
        showinfo(title = "Load session", message = message)
        return False
    #Label columns and the time column are set first (no questions while loading)
    if session.get("label_col"):
        dat.current_label_col = session["label_col"]
    if session.get("time_col"):
        dat.time_col_string = session["time_col"]
    dat.session_steps = []
    if data_file:
        Menu_functions_FILE.load_csv(root, dat, filename = data_file)
        if not dat.df_loaded:
            return stop("Session not completely loaded: the data could not be loaded")
        tick(k); k += 1
        if cancelled():
            return stop("Session loading cancelled after loading the data")
    if video_dir:
        Menu_functions_VIDEO.save_wd(dat, foldername = video_dir)
        tick(k, dat.wd is not None); k += 1
        if dat.wd is None or cancelled():
            return stop("Session not completely loaded: the video directory was not set")
    for st in steps:
        try:
            if st["step"] == "acc_metrics":
                compute_acc_metrics(dat, st["columns"])
            elif st["step"] == "find_dives":
                Menu_functions_ANALYSIS.find_dives(root, dat, depth_col = st["depth_col"])
            tick(k); k += 1
        except (KeyError, ValueError, TypeError) as e:
            tick(k, False); k += 1
            print(f"{names[st['step']]} could not be redone: {e}")
        if cancelled():
            return stop(f"Session loading cancelled after: {names[st['step']]}")
    #Label columns of the session that are not in the data yet
    if dat.df_loaded:
        for col in session.get("label_cols", []):
            if col not in dat.df.columns:
                dat.df[col] = 0
            if col not in dat.all_label_col:
                dat.all_label_col.append(col)
    dat.annotate_selection.set(bool(session.get("annotate_selection", False)))
    #Plot columns and window
    if dat.df_loaded:
        cols = list(dat.df.columns)
        p_cols = [cols.index(c) for c in session.get("plot_cols", []) if c in cols]
        if p_cols:
            dat.p_cols = p_cols
        if session.get("window"):
            dat.sub_min, dat.sub_max = session["window"]
        Menu_functions_PLOT.plot_dat(root, dat)
    #Video and frame
    if session.get("video") and dat.wd is not None:
        file = find_video_file(dat.wd, session["video"])
        if file is None:
            tick(k, False)
            close()
            showinfo(title = "Load session", message = f"The video {session['video']} is not in the video directory - the rest of the session is loaded")
        else:
            Menu_functions_VIDEO.load_avi(root, dat, dat.wd + "/" + file)
            if dat.video_loaded:
                dat.frame = int(session.get("frame") or 0)
                Keyboard_functions.plot_frame(root, dat)
                if dat.df_loaded and session.get("window") and not dat.video_only:
                    dat.sub_min, dat.sub_max = session["window"]
                    Menu_functions_PLOT.plot_dat(root, dat)
            tick(k, dat.video_loaded)
    close()
    dat.session_file = path
    add_recent_session(path)
    give_back_focus(root)
    print("Session loaded: " + path)
    return True

def fill_recent_menu(root, dat, menu):
    #File - Recent sessions: the last sessions saved or loaded on this computer
    menu.delete(0, "end")
    recent = recent_sessions()
    if not recent:
        menu.add_command(label = "(none yet)", state = "disabled")
    for f in recent:
        menu.add_command(label = f, command = lambda f = f: load_session(root, dat, f))

class Menu_functions_FILE(Data_Frame):

    def load_csv(self,dat,filename = None):
############
# load_csv #
############
# This function reads a selected csv file into low_memory
# The file is the raw data - this file will not be modified, rather additonal files are created to store analysed data.
        #Check to see if view_only mode is selected
        if dat.view_only:
            filename = dat.filename
        elif filename:
            pass                        #given (a session being loaded)
        else:
        #otherwise open a dialog box to select a file from
            file_types = (('csv files', '*.csv'),('All files', '*.*'))
            filename = fd.askopenfilename(
                        title='Open a file',
                        filetypes=file_types)

        #Stop if no file was selected
        if not filename:
            return

        print("LOADING.... " + filename)
        dat.filename = filename
        dat.session_steps = []          #analysis steps run on this data (saved in a session)
        #Real data replaces the video-only placeholder
        end_video_only(dat, self)

        #Create a new window to show a prompt to wait
        wtemp = tk.Toplevel(self)
        wtemp.title("Loading data")
        wtemp.geometry("400x200")
        wtemp.attributes('-topmost',True)
        tk.Label(wtemp, text="Please wait - this may take a while").pack()
        self.update()

        #Read the data - if only one column is found, try tab and then semicolon delimiters
        dat.df = pd.read_csv(filename,low_memory=False,on_bad_lines="skip")
        for sep, sep_name in (('\t', "Tab"), (';', "Semicolon")):
            if len(dat.df.columns) > 1:
                break
            print(sep_name + " delimited")
            dat.df = pd.read_csv(filename,sep=sep,low_memory=False)

        wtemp.destroy() #Remove the prompt window

        if len(dat.df.columns) == 1:
            showinfo(title='File error',message='Could not load the columns, please check the file.')
            return

        dat.nrow = len(dat.df)

        #If there is no "Timestamp" column, choose one
        print(dat.time_col_string)
        if dat.time_col_string not in dat.df.columns:
            s_col = ask_column(self, "Please select the DateTime column", dat.df.columns.tolist(), initial = 'Select DateTime column')
            if s_col is None:
                print("No DateTime column chosen - loading cancelled")
                return
            dat.time_col_string = s_col
        dat.time_col = dat.df.columns.get_loc(dat.time_col_string)

        #We try a range of DateTime formats as this may vary between files
        for s_format in ("%Y/%m/%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S.%f", "%d/%m/%Y %H:%M:%S.%f", "%d.%m.%Y %H:%M:%S.%f", "mixed"):
            try:
                dat.df[dat.time_col_string] = pd.to_datetime(dat.df[dat.time_col_string],format = s_format,utc =utc)
                break
            except (ValueError, TypeError):
                continue
        else:
            showinfo(title='File error',message='Could not read the dates in column ' + dat.time_col_string)
            return
        print(dat.df.loc[0,dat.time_col_string])

        #Get the sampling frequency of the data
        dat.frequency = sampling_rate(dat.df[dat.time_col_string])
        print("Sampling rate is: " + str(dat.frequency))

        #############################
        #Load data already processed
        #############################
        ###############
        # 1- OUT file #
        ###############
        pre,ext = os.path.splitext(dat.filename)
        out_file = pre + "_OUT.csv"
        standard_cols = OUT_STANDARD_COLUMNS      #video link and frame metric columns (not labels)
        dat.old_out_labels = False

        if os.path.exists(out_file):
            temp_df = pd.read_csv(out_file,low_memory=False)

            #Label columns are all the saved columns except the standard video columns
            dat.all_label_col = [col for col in temp_df.columns if col not in standard_cols]

            #Copy the saved columns into the data
            #(saved annotations replace any column with the same name in the raw file)
            for col in temp_df.columns:
                dat.df[col] = temp_df[col]

            dat.out_file_loaded = True
            #An OUT file of the older VANTAGE: labels on the data rows (this version also saves frame metrics)
            dat.old_out_labels = (not any(c in temp_df.columns for c in FRAME_METRICS) and
                                  any((pd.to_numeric(temp_df[c], errors = 'coerce').fillna(0) != 0).any() for c in dat.all_label_col))
            disable_button(dat, 'btn_2')
            print("OUT file loaded")
            print(list(temp_df.columns))

        # Ensure the label column exists
        if dat.current_label_col not in dat.df.columns:
            print("creating new label column: " + dat.current_label_col)
            dat.df[dat.current_label_col] = 0
        if dat.current_label_col not in dat.all_label_col:
            dat.all_label_col.append(dat.current_label_col)

        # Columns that should exist with default values
        default_cols = {
            "vid": "NA",
            "frame": "NA",
            "vid_time": "NA",
            "cfilter": 0,
            "BEHAV": 0
        }
        for col, default_val in default_cols.items():
            if col not in dat.df.columns:
                dat.df[col] = default_val
        link_columns_as_object(dat)

        ##########################
        # 2- DIVES and YOLO files #
        ##########################
        #Only add columns that are not already in the data
        for suffix, label in (("_DIVES.csv", "DIVES"), ("_YOLO.csv", "YOLO")):
            extra_file = pre + suffix
            if os.path.exists(extra_file):
                temp_df = pd.read_csv(extra_file,low_memory=False)
                new_cols = [col for col in temp_df.columns if col not in dat.df.columns]
                dat.df = dat.df.join(temp_df[new_cols])
                print(label + " file loaded")

        dat.col_names = dat.df.columns

        #Set data flag
        dat.df_loaded = True
        disable_button(dat, 'btn_1')

        #Add the first data entry as IMU_date
        dat.IMU_date = dat.df.iloc[0,dat.time_col]
        print(dat.IMU_date)
        #Labels are saved on the video frames - fill the label columns (if the video directory is set)
        dat.labels = None
        if sync_labels_with_data(dat) is False:
            #Project of the older VANTAGE not converted: the data is not used
            dat.df_loaded = False
            dat.old_out_labels = False
            return
        #A video loaded in video-only mode: place it on the data clock with its sync (or the nearest one)
        if dat.video_loaded and hasattr(dat, "cam_start"):
            resolve_video_start(dat, dat.video_name)
            rebuild_labels(dat)
        #Plot the data
        Menu_functions_PLOT.plot_dat(self, dat)

    def view_data(self,dat):
        if dat.video_loaded and hasattr(dat, "vid_idx_start"):
            wview = tk.Toplevel(self)
            wview.geometry("1000x1000")

            # Create a Treeview widget
            tree = ttk.Treeview(wview, columns=list(dat.df.columns), show="headings")
            # Add columns to Treeview
            for col in dat.df.columns:
                tree.heading(col, text=col)
                tree.column(col, width=100)

            tree.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

            # Create a vertical scrollbar
            vertical_scrollbar = ttk.Scrollbar(wview, orient='vertical', command=tree.yview)
            vertical_scrollbar.grid(row=0, column=1, sticky='ns')
            tree.configure(yscrollcommand=vertical_scrollbar.set)

            # Create a horizontal scrollbar
            horizontal_scrollbar = ttk.Scrollbar(wview, orient='horizontal', command=tree.xview)
            horizontal_scrollbar.grid(row=1, column=0, sticky='ew')
            tree.configure(xscrollcommand=horizontal_scrollbar.set)

            # Configure grid weights for resizing
            wview.grid_rowconfigure(0, weight=1)
            wview.grid_columnconfigure(0, weight=1)

            data_to_insert = [tuple(row) for row in dat.df[dat.vid_idx_start:dat.vid_idx_end].values.tolist()]
            for item in data_to_insert:
                tree.insert("", "end", values=item)
        else:
            print('load and sync a video first')

    def f_quit(self,dat):
        asked = False
        if dat.bexported == False and dat.view_only == False:
            #Yes - save and exit; No - exit without saving; Cancel - stay
            res = tk.messagebox.askyesnocancel("Close without saving","New ANNOTATIONS aren't saved. Save them now?")
            if res is None:
                return
            if res:
                Menu_functions_EXPORT.export_events(self,dat)
            asked = True
        #The session (data, video directory, plots, video and frame)
        if (dat.df_loaded or dat.wd is not None) and not dat.view_only:
            where = default_session_file(dat)
            res = tk.messagebox.askyesnocancel("Save session", "Save the session before closing?" + (f"\n\n{where}" if getattr(dat, "session_file", None) else ""))
            if res is None:
                return
            if res and save_session(self, dat, getattr(dat, "session_file", None)) is None:
                return
            asked = True
        if not asked and not tk.messagebox.askyesno("Exit","Are you sure?"):
            return
        self.destroy()
        sys.exit()

    def add_synch_button(self,dat):
        dat.btn_SYNC = tk.Button(dat.video_frame,text = "SYNC", command=lambda:Button_functions.set_time(dat))
        dat.btn_SYNC.place(relx = 0.01,rely= 0.95)
        if dat.vid_date_set:
            dat.btn_SYNC.configure(bg = 'green')
        else:
            dat.btn_SYNC.configure(bg = 'red')

class Menu_functions_VIDEO(Data_Frame):
    def confirm_start_times(self,dat):
        #Confirm the camera start time of every video that has not been confirmed yet, one after the other.
        if dat.wd is None or not hasattr(dat, "vt"):
            showinfo(title='Video start times', message="Set the video directory first")
            return
        todo = [v for v in list_videos(dat.wd) if camera_start(dat, v) is None]
        if not todo:
            showinfo(title='Video start times', message="All videos have a confirmed start time")
            return
        n_asked = n_skipped = 0
        for video in todo:
            path = dat.wd + "/" + video
            index = video_index_for(dat, path)
            if index is None:
                n_skipped += 1
                continue
            answer = ask_start_time(self, dat, video, path, index)
            if answer is None:
                n_skipped += 1
                if not tk.messagebox.askyesno("Video start times", f"{video} skipped. Go on with the next video?"):
                    break
                continue
            set_camera_start(dat, video, *answer)
            n_asked += 1
        message = f"Start times confirmed: {n_asked} confirmed, {n_skipped} skipped."
        print(message)
        showinfo(title='Video start times', message=message)
        if dat.video_only and n_asked:
            start_video_only(self, dat)       #add the newly confirmed videos to the placeholder data
        else:
            rebuild_labels(dat)

    def load_avi(self,dat,filename = ""):
        ############
        # load_avi #
        ############
        #Only proceed if the working directory has been set
        if dat.wd is None:
            showinfo(title='No video directory',message="Set the video directory first")
            return

        #Check to see if view_only mode is selected
        if (dat.view_only):
            filename = dat.vid1
        elif filename == "":
            filename = fd.askopenfilename(
                        title='Open a file',
                        initialdir=dat.wd,
                        filetypes=VIDEO_FILE_TYPES)
        if not filename:
            return

        #The video has to be in the video directory
        video_name = os.path.basename(filename)
        if vt_row(dat, video_name) is None:
            showinfo(title='Video not found', message=f"{video_name} is not in the video directory. Choose a video from the video directory, or set the directory again.")
            return

        #No TS data: label the videos alone, on placeholder data covering every video in the folder
        if not dat.df_loaded or (dat.video_only and video_name not in dat.video_only_videos):
            if not start_video_only(self, dat):
                return
            if video_name not in dat.video_only_videos:
                print(f"{video_name} not loaded - its start time was not confirmed")
                return

        #Real timestamp of every frame (built once per video, saved as <video>_frames.csv)
        index = video_index_for(dat, filename)
        if index is None or index.n_frames == 0:
            if not labelled_video_changed(filename):
                showinfo(title='Video error', message=f"Could not read {video_name}")
            return
        #Camera time of the first frame - confirmed by the user the first time the video is used
        cam_start = confirm_video_start(self, dat, video_name, filename, index)
        if cam_start is None:
            print(f"{video_name} not loaded - its start time was not confirmed")
            return
        dat.cam_start = cam_start
        dat.vid_last_date = cam_start.timestamp() #(kept for the config file)
        dat.vid1 = filename
        dat.video_name = video_name
        dat.vid = cv2.VideoCapture(dat.vid1)
        dat.vindex = index
        dat.fps = index.fps
        dat.frame_count = index.n_frames
        print(f"Frame count: {dat.frame_count}")
        print(f"FPS: {dat.fps:.3f}  Duration: {index.duration:.3f} s")


        videos = list_videos(dat.wd)
        dat.v_num = videos.index(video_name) if video_name in videos else 0
        pre,ext = os.path.splitext(filename)
        dat.frame = 0
        print(video_name)

        resolve_video_start(dat, video_name)

        dat.frame = 0
        dat.frame_date = dat.vid_start_date + timedelta(seconds = frame_seconds(dat, dat.frame))
        s, dat.image = seek_read(dat.vid, dat.vindex, dat.frame)
        if not s:
            showinfo(title='Video error', message=f"Could not read the first frame of {video_name}")
            return
        dat.video_loaded = True
        dat.image = cv2.cvtColor(dat.image, cv2.COLOR_BGR2RGB)
        dat.image = cv2.resize(dat.image,(dat.video_frame.winfo_width(),int(dat.video_frame.winfo_width()/1.5)))

        dat.image = Image.fromarray(dat.image)
        dat.image = ImageTk.PhotoImage(dat.image)
        dat.panel = tk.Label(dat.video_frame,image=dat.image)
        dat.panel.image = dat.image
        dat.panel.grid(column = 0, row = 0,sticky = 'nesw')

        #Disable the cheatsheet button if it exists
        disable_button(dat, 'btn_5')

        ########################################
        #Add navigation bar and squashed image
        ########################################

        #Nav Bar
        # define the callback function for the trackbar
        def on_trackbar(ival):
            #Only when the trackbar is moved to another frame - not when it follows the video (show_frame_number)
            if int(float(ival)) == dat.frame:
                return
            dat.frame = int(float(ival))
            Keyboard_functions.plot_frame(self,dat)

        dat.tbar = tk.Scale(from_=0, to=dat.frame_count-1, orient=tk.HORIZONTAL, command=on_trackbar, showvalue= 1,length = dat.video_frame.winfo_width())
        dat.tbar.place(in_=dat.panel ,relx = 0,rely = 1  )

        #Squashed Img
        try:
            dat.sq_panel.destroy()
        except (AttributeError, tk.TclError):
            pass
        squash_file = pre + "_squash.jpg"
        has_squash = os.path.exists(squash_file)
        if has_squash:
            dat.sq_img = cv2.imread(squash_file)
            dat.sq_img = cv2.cvtColor(dat.sq_img, cv2.COLOR_BGR2RGB)
            #Make sure the squashed image is rotated correctly
            if dat.sq_img.shape[0] > dat.sq_img.shape[1]: #height > width
                dat.sq_img =cv2.rotate(dat.sq_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            print(f"Squashed image width: {dat.sq_img.shape[1]}")

            dat.sq_img_re = cv2.resize(dat.sq_img,(dat.video_frame.winfo_width(),50))
            dat.sq_img_re = Image.fromarray(dat.sq_img_re)
            dat.sq_img_re = ImageTk.PhotoImage(dat.sq_img_re)
            dat.sq_panel = tk.Label(image=dat.sq_img_re)
            dat.sq_panel.image = dat.sq_img_re
            dat.sq_panel.place(in_ = dat.tbar, relx = 0, rely = 1)
            #Add a function to the image
            dat.sq_panel.bind("<Button-1>",lambda event:Button_functions.frame_from_squash(event,dat))
            dat.squash_loaded = True

        #Frame metrics: this video may have just been indexed or given a start time
        refresh_frame_metrics(dat)

        if(dat.date_set == 1 and dat.df_loaded == True):
            dat.ax_main.cla()

            last_row = len(dat.df) - 1
            dat.vid_idx_start = row_at_time(dat, dat.vid_start_date)
            dat.vid_idx_end = min(dat.vid_idx_start + int(dat.vindex.duration*dat.frequency), last_row)
            dat.sub_min = dat.vid_idx_start
            print(dat.sub_min)

            #Add the brightness of the squashed image to the data (column 'val')
            if has_squash:
                try:
                    #We only use the red channel and blur it to reduce noise
                    r, g, b = cv2.split(dat.sq_img)
                    blur = cv2.GaussianBlur(r,(11,11),0)
                    fps = int(round(dat.fps))
                    #Choose a window to smooth the data over (seconds)
                    window = 10
                    #Rolling mean of the red channel values over the chosen window
                    image_mean = pd.DataFrame(blur[-1,:]).rolling(fps*window).mean()

                    #Create a dataframe of the values and assign frame numbers (one image column per frame)
                    ts_diff = pd.DataFrame(image_mean.values,columns = ["val"]) #Smoothed values of the red channel
                    ts_diff['frame'] = range(len(ts_diff))
                    ts_diff['sq_seconds'] = pd.to_timedelta([frame_seconds(dat, f) for f in ts_diff.frame], unit = 's')
                    #Same time resolution as the data (pandas 3 does not merge 'us' with 'ns' times)
                    ts_diff[dat.time_col_string] = (dat.vid_start_date + ts_diff['sq_seconds']).astype(dat.df[dat.time_col_string].dtype)
                    ts_diff =  ts_diff[[dat.time_col_string,'val']]

                    #Normalize the val column
                    ts_diff['val'] = (ts_diff['val'] - np.min(ts_diff['val'])) / (np.max(ts_diff['val']) - np.min(ts_diff['val']))

                    if "val" not in dat.df.columns:
                        dat.df = dat.df.assign(val = 0)

                    merged_df = pd.merge_asof(dat.df, ts_diff, on = dat.time_col_string, direction = 'nearest')
                    dat.df['val'] = merged_df['val_y'].fillna(merged_df['val_x'])
                except (ValueError, KeyError, cv2.error) as e:
                    print("Could not add the squashed image values:", e)

            #Main plot - the data covered by this video
            dat.plot_columns(dat.ax_main, np.arange(dat.vid_idx_start, dat.vid_idx_end, 1))
            dat.temp_vline1 =  dat.ax_main.axvline(x = dat.df.iloc[dat.vid_idx_start,dat.time_col],color = 'blue')
            dat.temp_vline2 =  dat.ax_main.axvline(x = dat.df.iloc[dat.vid_idx_end,dat.time_col],color = 'blue')
            dat.figure_main.canvas.draw()

            #Zoom plot - the first 1000 points of the video
            dat.sub_max = dat.sub_min + 1000
            dat.clamp_window()
            dat.redraw_zoom()
            self.update()
        #The dashed line (the data point SYNC matches the video frame to) moves to the frame shown, so pressing
        #SYNC straight away keeps the video where it is
        if dat.df_loaded and not dat.video_only:
            dat.select_point(dat.frame_date)
            try:
                dat.redraw_zoom()
                dat.follow_frame(dat.frame_date)
            except AttributeError: #Nothing plotted yet
                pass
        #Add button to synchronize time
        Menu_functions_FILE.add_synch_button(self,dat)

    def load_audio(self,dat):
        if not needs_real_data(dat, "Load wav"):
            return
        file_types = (('wav files', '*.wav'),('All files', '*.*'))
        filename = fd.askopenfilename(
                    title='Open a file',
                    filetypes=file_types)
        if not filename:
            return

        #Read the wav file and get the sampling frequency
        dat.frequency, input_data = read(filename)
        dat.df = pd.DataFrame()
        dat.df['aud'] = input_data
        #Get the duration in seconds
        aud_dur = dat.df.shape[0] / dat.frequency
        #Create a column for the audio time in seconds
        dat.df = dat.df.assign(seconds = np.linspace(0., aud_dur, dat.df.shape[0]))

        start_time = os.path.getctime(filename) #Time the wav file was created - if the file was extracted from video it will most likely not preserve the time
        # Convert to timestamp
        start_time = datetime.fromtimestamp(start_time)

        #Assign the Timestamp column to the data
        dat.df = dat.df.assign(Timestamp = "NA")
        dat.df.Timestamp = [start_time + timedelta(seconds=sec) for sec in dat.df.seconds]
        s_format =  "%Y-%m-%d %H:%M:%S.%f"
        dat.df.Timestamp = pd.to_datetime(dat.df.Timestamp,format = s_format,utc =utc)

        #Save the column number associated with the Timestamp
        dat.time_col_string = "Timestamp"
        dat.time_col = dat.df.columns.get_loc("Timestamp")

        #Get the number of rows
        dat.nrow = len(dat.df)

        if dat.current_label_col not in dat.df:
            dat.df[dat.current_label_col] = 0

        #Video headings
        dat.df["vid"] = "NA"
        dat.df["frame"] = "NA"
        dat.df["vid_time"] = "NA"
        link_columns_as_object(dat)
        dat.df["cfilter"] = 0

        if 'BEHAV' not in dat.df:
            dat.df['BEHAV'] = 0

        dat.col_names = dat.df.columns

        #Set data flag
        dat.df_loaded = True
        disable_button(dat, 'btn_1')

        print("Audio loaded")

    def save_wd(self, foldername = None):
        #Check to see if view_only mode is selected
        if self.view_only:
            foldername = self.wd
        elif not foldername:
            foldername = fd.askdirectory()
        if not foldername:
            print("No folder chosen")
            return
        #Start time and sync of every video, from the header of its _frames.csv.
        #A project of the older VANTAGE (vt.csv) is only converted if the user agrees; vt.csv is kept as vt_old.csv.
        vt_file = foldername + "/vt.csv"
        old = None
        agreed = False
        if os.path.exists(vt_file):
            try:
                old = read_old_vt(vt_file, foldername)
            except (OSError, ValueError, KeyError) as e:
                print(f"Could not read {vt_file}: {e}")
                old = None
            if old is not None and not self.view_only:
                files = [vt_file]
                if self.df_loaded and has_old_out_labels(self):
                    files.append(os.path.splitext(self.filename)[0] + "_OUT.csv")
                if not ask_convert_old_project(files):
                    showinfo(title = "Project not converted", message = OLD_PROJECT_DECLINED)
                    print("Video directory not set - project of an older VANTAGE not converted")
                    return
                agreed = True
                #First the frame index of every video (the slow part; can be cancelled and continued later)
                paths = [foldername + "/" + v for v in list_videos(foldername)]
                if not index_videos(self, paths):
                    conversion_cancelled(self, paths)
                    return
                print("Converting " + vt_file + " - start times and syncs are now kept in each video's _frames.csv")
                for video, info in old.items():
                    merged = read_clip_info(foldername + "/" + video)
                    merged.update(info)
                    write_clip_info(foldername + "/" + video, merged)
                renamed = retire_old_file(vt_file)
                print(f"{len(old)} videos converted; vt.csv kept as {os.path.basename(renamed)}")
                old = None
        self.wd = foldername
        disable_button(self, 'btn_4')
        self.bwd_set = True
        print("Directory changed: " + self.wd)
        self.vt = clip_table(self.wd, extra = old)
        self.vt_present = True
        if (self.vt["set"] == 1).any():
            print("date already set")
            self.date_set = 1

        #Labels are saved on the video frames (in each video's _frames.csv)
        self.labels = None
        if sync_labels_with_data(self, agreed) is False:
            #The data's OUT file (older VANTAGE) was not converted: the video directory is not used
            self.wd = None
            self.bwd_set = False
            if hasattr(self, "vt"):
                del self.vt

class Menu_functions_PLOT(Data_Frame):
    def plot_dat(self,dat):

        iscale = 0.95

        #Try to clear existing plot
        try:
            dat.figure_canvas_zoom.get_tk_widget().destroy()
            dat.figure_canvas_main.get_tk_widget().destroy()
        except (AttributeError, tk.TclError):
            pass

        #Keep the zoom window inside the data (small files have fewer rows than the default window)
        dat.clamp_window()

        #Plot zoom figure
        dat.figure_zoom = Figure(figsize = (dat.data_frame.winfo_width()/self.winfo_fpixels('1i')*iscale,(dat.data_frame.winfo_height()*0.7)/dat.data_frame.winfo_fpixels('1i')*iscale),dpi = 100)#Zoom figure with subset according to slider
        dat.figure_canvas_zoom = FigureCanvasTkAgg(dat.figure_zoom, dat.data_frame)
        dat.ax_zoom = dat.figure_zoom.add_subplot()

        dat.plot_columns(dat.ax_zoom, np.arange(dat.sub_min,dat.sub_max,dat.zoom_int))
        dat.ax_zoom.legend(loc='center left', bbox_to_anchor=(0.85, 0.9))
        dat.ax_zoom.set_xlabel('X-axis Label')

        dat.vline3 = dat.ax_zoom.axvline(x = dat.df.iloc[dat.sub_min,dat.time_col],color = 'green', linestyle = '--')

        #Attach a function to the button press event in the main plot
        dat.figure_canvas_zoom.mpl_connect("scroll_event", dat.zoom_scroll)
        dat.figure_canvas_zoom.mpl_connect("draw_event", dat.on_zoom_draw)    #keeps the frame line (solid green) drawn
        dat.frame_line = None
        dat.figure_canvas_zoom.mpl_connect("button_press_event", dat.zoom_zoom)
        dat.figure_canvas_zoom.get_tk_widget().grid(column = 0, row = 0)

        #Plot main figure
        dat.figure_main = Figure(figsize = (dat.data_frame.winfo_width()/dat.data_frame.winfo_fpixels('1i')*iscale,(dat.data_frame.winfo_height()*0.3)/self.winfo_fpixels('1i')*iscale),dpi = 100) #Main figure with all data
        dat.figure_canvas_main = FigureCanvasTkAgg(dat.figure_main, dat.data_frame)
        dat.ax_main = dat.figure_main.add_subplot()

        #Plot about 2000 points of the whole dataset (at least every point for small files)
        i_int = max(1, round(dat.nrow/2000))
        dat.plot_columns(dat.ax_main, np.arange(0,(dat.nrow),i_int))
        dat.vline1 = dat.ax_main.axvline(x = dat.df.iloc[dat.sub_min,dat.time_col],color = 'red')
        dat.vline2 = dat.ax_main.axvline(x = dat.df.iloc[dat.sub_max,dat.time_col],color = 'red')

        #Attach a function to the button press event in the main plot
        dat.figure_canvas_main.mpl_connect("button_press_event", dat.main_zoom)
        dat.figure_canvas_main.get_tk_widget().grid(column = 0, row = 1,columnspan = 2)

        disable_button(dat, 'btn_3')
        dat.bplot = True

    def choose_axes(self,dat):
        w2 = tk.Toplevel(self)
        w2.title("Plotting axes")
        w2.geometry("800x1000")
        w2.attributes('-topmost',True)

        dat.col_names = dat.df.columns
        col_vars = [] #One checkbox variable per column

        def fapply():
            dat.p_cols = [c for c, var in enumerate(col_vars) if var.get() == 1]
            w2.destroy()

        tk.Button(w2,text = "Apply",command = fapply).pack()

        ix = 0
        iy = 50
        for c, col_name in enumerate(dat.col_names):
            #Tick the columns that are currently plotted
            var = tk.IntVar(w2, value = 1 if c in dat.p_cols else 0)
            col_vars.append(var)
            tk.Checkbutton(w2, text=col_name,variable=var, onvalue=1, offvalue=0 ).place(x = ix, y=iy)

            iy = iy + 100
            if iy > 1000:
                iy = 50
                ix = ix + 150

    def plot_spec(self,dat):
        if not needs_real_data(dat, "Spectrogram"):
            return

        t_df = dat.df.iloc[np.arange(dat.dive_min,dat.dive_max,1),:]
        plt.specgram(t_df["accX"], Fs = dat.frequency)
        plt.title('matplotlib.pyplot.specgram() Example\n',
                  fontsize = 14, fontweight ='bold')
        plt.show()
    def notch_filter(dat):
        if not needs_real_data(dat, "Notch filter"):
            return
        t_df = dat.df.iloc[np.arange(dat.dive_min,dat.dive_max,1),:]
        # Create subplot
        fig, ax = plt.subplots()
        plt.subplots_adjust(bottom=0.35)

        fs = dat.frequency  # Sample frequency (Hz)
        f0 = 4  # Frequency to be removed from signal (Hz)
        Q = 10  # Quality factor
        # Design notch filter
        b, a = signal.iirnotch(f0, Q, fs)
        y_notched = signal.filtfilt(b, a, t_df["accZ"])

        l, = plt.plot(y_notched)

        # Create axes for frequency and amplitude sliders
        axfreq = plt.axes([0.25, 0.15, 0.65, 0.03])
        axremove = plt.axes([0.25, 0.1, 0.65, 0.03])
        axq = plt.axes([0.25, 0.05, 0.65, 0.03])
        # Create a slider from 0.0 to 20.0 in axes axfreq
        freq_base = Slider(axfreq, 'Base Frequency', 1, 100, dat.frequency)

        # Create a slider from 0.0 to 10.0 in axes axfreq
        freq_remove = Slider(axremove, 'Frequency to remove', 1,
                            fs, 4, valstep=0.1)

        qs = Slider(axq, 'Q', 0,
                            30, 10, valstep=0.1)

        # Create fuction to be called when slider value is changed

        def update(val):
            f = int(freq_base.val)
            fr = freq_remove.val
            q = qs.val
            b, a = signal.iirnotch(fr, q, f)
            y_notched = signal.filtfilt(b, a, t_df["accZ"])
            l.set_ydata(y_notched)

        # Call update function when slider value is changed
        freq_base.on_changed(update)
        freq_remove.on_changed(update)
        qs.on_changed(update)

        # display graph
        plt.show()

    def plot_audio(self,dat):
        plot_perc = dat.video_width/1440

        #Try to clear existing plot
        try:
            dat.figure_canvas_audio.get_tk_widget().destroy()
        except (AttributeError, tk.TclError):
            pass

        #Update Audio plot
        if dat.audio_present == True:
            print("Plotting audio")
            dat.sub_window = dat.sub_max - dat.sub_min
            dat.aud_window = int((dat.sub_window*640)/2)

            dat.aud_point = int(dat.frame*640)
            if dat.frame > 1:
                dat.aud_min = dat.aud_point - dat.aud_window
            else:
                dat.aud_min = dat.aud_point
            dat.aud_max = dat.aud_point + dat.aud_window
            #Make sure the window does not stretch past the available data
            if(dat.aud_max > len(dat.audio)):
                dat.aud_max = (len(dat.audio) -1)

            dat.figure_audio = Figure(figsize = (6*plot_perc,4*plot_perc),dpi = 100)#Zoom figure with subset according to slider
            dat.figure_canvas_audio = FigureCanvasTkAgg(dat.figure_audio, self)
            dat.ax_audio = dat.figure_audio.add_subplot()
            dat.ax_audio.plot(dat.audio.Timestamp[np.arange(dat.aud_min,dat.aud_max,10)],dat.audio.aud[np.arange(dat.aud_min,dat.aud_max,10)])
            dat.ax_audio.legend(loc='center left', bbox_to_anchor=(0.9, 0.5))

            #Attach a function to the button press event in the main plot
            dat.figure_canvas_audio.mpl_connect("scroll_event", dat.audio_scroll)
            dat.figure_canvas_audio.mpl_connect("button_press_event", dat.audio_zoom)

            dat.figure_canvas_audio.get_tk_widget().place(in_ = dat.figure_canvas_zoom.get_tk_widget(),relx = 1, rely =0)
        else:
            print("No audio files")

def compute_acc_metrics(dat, acc_cols):
    #Accelerometer metrics (smoothed and dynamic acc, pitch, roll, VeDBA...) from the three acc columns
    s_ax, s_ay, s_az = acc_cols
    #First make sure they are numeric
    for col in acc_cols:
        dat.df[col] = pd.to_numeric(dat.df[col], errors='coerce').interpolate()

    #Fix broken/sticky ACC data:
    #values that do not change from one sample to the next are replaced by interpolation
    for col, prev_col, diff_col in zip(acc_cols, ("accX2","accY2","accZ2"), ("accXdiff","accYdiff","accZdiff")):
        dat.df[prev_col] = dat.df[col].shift(1, fill_value = 9999) #previous value
        dat.df[diff_col] = dat.df[col] - dat.df[prev_col]
        dat.df.loc[np.round(dat.df[diff_col], 3) == 0, col] = np.nan
        dat.df[col] = dat.df[col].interpolate()

    #Find the sampling rate
    rate = sampling_rate(dat.df[dat.time_col_string])
    print("Sampling rate is: " + str(rate))
    rolling_window1 = rate
    rolling_window2 = 8

    #Rolling mean of acc axes with chosen window
    dat.df["ax_s"] = dat.df[s_ax].rolling(rolling_window1,center = True).mean()
    dat.df["ay_s"] = dat.df[s_ay].rolling(rolling_window1,center = True).mean()
    dat.df["az_s"] = dat.df[s_az].rolling(rolling_window1,center = True).mean()

    dat.df["ax_std"] = dat.df[s_ax].rolling(rolling_window2,center = True).std()
    dat.df["ay_std"] = dat.df[s_ay].rolling(rolling_window2,center = True).std()
    dat.df["az_std"] = dat.df[s_az].rolling(rolling_window2,center = True).std()

    #Normalize acc axes to -1..1 using the range of the three acc axes
    acc_min = dat.df[acc_cols].min().min()
    acc_max = dat.df[acc_cols].max().max()
    dat.df["ax_NORM"] = 2*(dat.df.loc[:,s_ax] - acc_min)/(acc_max-acc_min)*1 -1
    dat.df["ay_NORM"] = 2*(dat.df.loc[:,s_ay] - acc_min)/(acc_max-acc_min)*1 -1
    dat.df["az_NORM"] = 2*(dat.df.loc[:,s_az] - acc_min)/(acc_max-acc_min)*1 -1

    #Dynamic acceleration
    dat.df["ax_d"] = dat.df[s_ax] - dat.df["ax_s"]
    dat.df["ay_d"] = dat.df[s_ay] - dat.df["ay_s"]
    dat.df["az_d"] = dat.df[s_az] - dat.df["az_s"]

    #Metrics calculation
    dat.df["pitch"] = np.arctan2(dat.df.loc[:,"ax_s"], np.sqrt(dat.df.loc[:,"ay_s"]**2 + dat.df.loc[:,"az_s"]**2))#*180/np.pi
    dat.df["roll"] = np.arctan2(dat.df.loc[:,"ay_s"], np.sqrt(dat.df.loc[:,"ax_s"]**2 + dat.df.loc[:,"az_s"]**2))#*180/np.pi
    dat.df["vedba"] = np.sqrt(dat.df["ax_d"]**2 + dat.df["ay_d"]**2 + dat.df["az_d"]**2)
    dat.df["vedba_std"] = dat.df['vedba'].rolling(rolling_window2,center = True).std()

    #Rolling SD of pitch (for foraging dive estimation) over 2 seconds
    dat.df["pitch_rm"] = dat.df['pitch'].rolling((rolling_window1*2), center = True).std()
    #Remembered for the session (Save session... replays it)
    record_session_step(dat, {"step": "acc_metrics", "columns": list(acc_cols)})

class Menu_functions_ANALYSIS(Data_Frame):
    def acc_metrics(self,dat):
        if not needs_real_data(dat, "ACC metrics"):
            return
        #Choose the columns with the accelerometer data
        wtemp = tk.Toplevel(self)
        wtemp.title("Please select the Accelerometer columns")
        wtemp.geometry("600x400")
        wtemp.attributes('-topmost',True)

        #ACC XYZ column selection
        dat.ax_col = tk.StringVar()
        dat.ax_col .set('Select accX column')
        dat.ay_col = tk.StringVar()
        dat.ay_col .set('Select accY column')
        dat.az_col = tk.StringVar()
        dat.az_col .set('Select accZ column')

        # Column name options
        column_names = dat.df.columns.tolist()

        #accX
        ax_menu = tk.OptionMenu(wtemp, dat.ax_col, *column_names)
        tk.Label(wtemp, text="Choose accX column").grid(row=0, column=0)
        ax_menu.grid(row=0, column =1)

        #accY
        ay_menu = tk.OptionMenu(wtemp, dat.ay_col, *column_names)
        tk.Label(wtemp, text="Choose accY column").grid(row=1, column=0)
        ay_menu.grid(row=1, column =1)

        #accZ
        az_menu = tk.OptionMenu(wtemp, dat.az_col, *column_names)
        tk.Label(wtemp, text="Choose accZ column").grid(row=2, column=0)
        az_menu.grid(row=2, column =1)

        #Function when the "Apply button is pressed"
        def tapply():
            s_ax = dat.ax_col.get()
            s_ay = dat.ay_col.get()
            s_az = dat.az_col.get()
            acc_cols = [s_ax, s_ay, s_az]
            if not all(col in dat.df.columns for col in acc_cols):
                messagebox.showwarning("ACC metrics", "Please choose all three accelerometer columns")
                return

            compute_acc_metrics(dat, acc_cols)
            wtemp.destroy()

        #Create the button and add the
        btnApply = tk.Button(wtemp,text = "Apply",command = tapply)
        btnApply.grid(row = 3, column = 0)

    def find_dives(self,dat,depth_col = None):
        if not needs_real_data(dat, "Find dives"):
            return
        #First specify the column with depth (given when a session is loaded)
        s_col = depth_col or ask_column(self, "Please select the column with depth (in m)", dat.df.columns.tolist(), initial = 'Select depth column')
        if s_col is None:
            return
        if s_col not in dat.df.columns:
            raise KeyError(s_col)
        record_session_step(dat, {"step": "find_dives", "depth_col": s_col})
        dat.depth_col_string = s_col
        dat.depth_col = dat.df.columns.get_loc(s_col)

        #Temporary(if I don't forget about it) - add a TagID column if not present
        if 'TagID' not in dat.df.columns:
            dat.df['TagID'] = 'x'

        #Automatic detection of dives
        print("Finding dives...")

        #Added for AX loggers where depth is actually pressure
        #We look at the minimum and maximum values of depth - if they are too large, it is pressure
        depth_values = pd.to_numeric(dat.df[dat.depth_col_string], errors='coerce')
        if(np.nanmin(depth_values) > 900 and np.nanmax(depth_values) > 2000):
            depth = depth_values.values
            offset = np.median(depth[depth < 1300])
            dat.df["Depth"] = (depth - offset) / 100
            dat.depth_col_string = "Depth"
            dat.depth_col = dat.df.columns.get_loc("Depth")
            print("Converted pressure to depth")

        if('DIVE' in dat.df):
            dat.dive_num = dat.df["DIVE"].max()
        else:
            dat.df['DIVE'] = 0
            dat.dive_num = 0

        #interpolate the values to match the ACC data
        dat.df.loc[:,dat.depth_col_string] =  dat.df.loc[:,dat.depth_col_string].interpolate()
        #Normalize for easier plotting
        dat.df["Depth_NORM"] = (dat.df.loc[:,dat.depth_col_string] - np.nanmin(dat.df.loc[:,dat.depth_col_string]))/(np.nanmax(dat.df.loc[:,dat.depth_col_string])-np.nanmin(dat.df.loc[:,dat.depth_col_string]))*2

        #Check if the dives have been processed before
        pre,ext = os.path.splitext(dat.filename)
        out_file = pre + "_DIVES.csv"

        if os.path.exists(out_file):
            print("Dives already done")
            #Only add the columns that are not already loaded (load_csv may have added them)
            dives = pd.read_csv(out_file,low_memory=False)
            new_cols = [col for col in dives.columns if col not in dat.df.columns]
            dat.df = dat.df.join(dives[new_cols])
            dat.dives_loaded = True
            return

        dat.bdives = True #Set the flag to show dive analysis is in progress.
        dat.df = dat.df.assign(dive = 0)
        dat.df = dat.df.assign(forage_dive = 0)
        dat.df.loc[round(dat.df.loc[:,dat.depth_col_string], 2) >= 0.4, 'dive'] = 1

        #Find changepoints for dives (1 = dive start, -1 = dive end)
        dat.df['dpoint'] = np.append(np.diff(dat.df['dive'].values), 0)
        dpoints = np.where(dat.df['dpoint'] != 0)[0] #Points where depth crosses the threshold line

        #We are assuming that the tag starts above the surface, so if the first data are below the threshold, we assume it is an error, and discard
        if len(dpoints) > 0 and dat.df['dpoint'].iloc[dpoints[0]] == -1:
            dat.df.iloc[dpoints[0], dat.df.columns.get_loc('dpoint')] = 0

        dive_starts = np.where(dat.df["dpoint"] == 1)[0]
        if len(dive_starts) == 0:
            showinfo(title='Find dives', message='No dives found (depth never goes below 0.4 m)')
            dat.bdives = False
            return

        #Get dive numbers
        dat.df = dat.df.assign(dive_num = np.nan,
                           first_pce_pitch= np.nan,
                           dive_max_depth= np.nan,
                           dive_dur= np.nan,
                           dive_max_temp= np.nan,
                           dive_behav= np.nan,
                           dive_behav2= np.nan,
                           dive_pitch_sd = np.nan,
                           forage = "normal")
        #These columns can hold text
        text_cols = ["dive_max_temp", "dive_behav", "dive_behav2", "dive_pitch_sd"]
        dat.df[text_cols] = dat.df[text_cols].astype(object)

        dive_num = 0

        #Create a new window to show a progress bar and cancel button
        w2 = tk.Toplevel(self)
        w2.title("Finding dives")
        w2.geometry("400x200")
        tk.Label(w2, text="Please wait - this may take a while").pack()
        def fcancel():
            dat.bdives = False
        w2.protocol("WM_DELETE_WINDOW", fcancel)
        #Place a cancel button
        tk.Button(w2,text = "Cancel",command = fcancel).pack()

        #Initiate the progress bar
        pb = ttk.Progressbar(w2, orient='horizontal', mode='determinate', length=100)
        pb.pack()
        print("Finding dives...")

        n_dives = len(dive_starts)
        for icounter, ipt in enumerate(dive_starts, start = 1):
            if dat.bdives == False:
                break
            #Update progress bar
            pb['value'] = round(icounter/n_dives,2)*100
            self.update()

            #Increment the dive number
            dive_num += 1

            #Starting row and Timestamp of the dive
            rstart = ipt
            dive_start_time = dat.df.at[rstart, dat.time_col_string]

            #End row and Timestamp of the dive
            next_dive_ends = np.where(dat.df["dpoint"][ipt:] == -1)[0]
            #Make sure there is a end to the dive within the df
            if len(next_dive_ends) > 0:
                #Get row number of dive end
                rend = ipt + next_dive_ends[0]

                temp_data = dat.df.loc[rstart:rend].reset_index()

                #Reset the dive column and forage column
                temp_data.dive = 0
                temp_data.forage_dive = 0

                #Timestamp
                dive_end_time = dat.df.at[rend, dat.time_col_string]
                #Duration of the dive (in seconds)
                dive_dur = (dive_end_time - dive_start_time).total_seconds()

                #Maximum depth of the dive
                dive_max_depth = temp_data[dat.depth_col_string].max()

                #Maximum temperature of dive
                dive_max_temp = "NA"#temp_data["Temp"].max()

                #Find the SD pitch of the dive (this indicates foraging when high - i.e. > 15 degrees)
                if "pitch" in temp_data.columns:
                    dive_pitch_sd = (temp_data.loc[:, "pitch"]*180/np.pi).std()
                else:
                    dive_pitch_sd = "NA"

                #Write the corresponding data to the df
                temp_data = temp_data.assign(dive_num=dive_num,
                                             dive_pitch_sd = dive_pitch_sd,
                                             dive_dur = dive_dur,
                                             dive_max_depth = dive_max_depth,
                                             dive_max_temp = dive_max_temp,
                                             d_rate = np.nan)

                #Behaviour of dive (foraging or not)
                #Do this only for dives > 3m (see Beck et al. 2000, Luque et al. 2008)
                #Beck CA, Bowen WD, Iverson SJ (2000) Seasonal changes in buoyancy and diving behaviour of adult grey seals. Journal of Experimental Biology 203:2323-2330
                #Luque SP, Arnould JPY, Guinet C (2008) Temporal structure of diving behaviour in sympatric Antarctic and subantarctic fur seals. Marine Ecology Progress Series 372:277-287

                if dive_max_depth >= 3:

                    #Mark as dive only if deep and long enough
                    if dive_dur >= 20:
                        temp_data.dive = 1

                    temp_data = temp_data.assign(d_depth = 0.0,
                                                 dt = 0.0)

                    #Calculate the rate of change for dives
                    for i in range(len(temp_data)-1):
                        temp_data.loc[i, "d_depth"] = temp_data.at[i+1, dat.depth_col_string] - temp_data.at[i, dat.depth_col_string]
                        temp_data.at[i, "dt"] = (temp_data.at[i+1, dat.time_col_string] - temp_data.at[i, dat.time_col_string]).total_seconds()
                    temp_data["d_rate"] = temp_data["d_depth"]/temp_data["dt"]

                    def f_scale(val,lower=0,upper=1):
                        val_out = ((upper-lower)*(val-min(val))/(max(val) - min(val)) )+ lower
                        return(val_out)
                    #Scale the rate of change
                    temp_data["d_rate"] = f_scale(temp_data["d_rate"],-1,1)

                    #Scale the depth
                    temp_data["depth_scale"] = f_scale(temp_data[dat.depth_col_string], 0,1)

                    #Find phases
                    #bottom phase is where Depth is > %50 of max depth and rate of change is between -0.5 and 0.5
                    try:
                        bottom_start = temp_data.loc[(temp_data['d_rate'] <= 0.5) & (temp_data['depth_scale'] > 0.5)].index[0]
                    except IndexError:
                        bottom_start = temp_data.loc[temp_data['depth_scale'] > 0.5].index[0]
                    try:
                        bottom_end = temp_data.loc[(temp_data['d_rate'] <= -0.5) & (temp_data['depth_scale'] < 0.5)].index[0]
                    except IndexError:
                        bottom_end = temp_data.loc[(temp_data['depth_scale'] < 0.5) & (temp_data[dat.time_col_string] > temp_data.iloc[bottom_start][dat.time_col_string])].index[0]

                    temp_data['dive_behav'] = temp_data['dive_behav'].astype(object)
                    behav_col = temp_data.columns.get_loc('dive_behav')
                    temp_data.iloc[0:bottom_start, behav_col] = 'descent'
                    temp_data.iloc[bottom_start:bottom_end, behav_col] = 'bottom'
                    temp_data.iloc[bottom_end:len(temp_data), behav_col] = 'ascent'
                    temp_data['dive_behav2'] = temp_data['dive_behav'] + '_' + temp_data['forage']

                #Select columns to export
                col_select = ["Depth_NORM","dive","forage_dive", "dpoint","d_rate", "dive_num", "dive_pitch_sd","first_pce_pitch", "dive_max_depth", "dive_dur", "dive_max_temp", "forage", "dive_behav", "dive_behav2"]
                dat.df.loc[rstart:rend, col_select] = temp_data.loc[:, col_select].values

        if dat.bdives == True:
            in_dive = dat.df['dive_num'].notna()
            dat.df.loc[in_dive, 'dive_id'] = dat.df.loc[in_dive, 'TagID'].astype(str) + '_' + dat.df.loc[in_dive, 'dive_num'].astype(int).astype(str)
            col_select = ["dive","dive_id","forage_dive", "dpoint","d_rate", "dive_num", "dive_pitch_sd","first_pce_pitch", "dive_max_depth", "dive_dur",  "dive_max_temp", "forage", "dive_behav", "dive_behav2"]

            if dat.view_only == False:
                dat.df.loc[:,col_select].to_csv(out_file,index = False)
                print("Dives SAVED")
            else:
                print("view only mode file not saved")

            dat.dives_loaded = True
            dat.bdives = False #Reset the flag
        else:
            print("Finding dives cancelled")
        w2.destroy()

    def squash_vid(self,dat):
        #Make the squashed image of every video that has none. The squashed image is made from the frame checks
        #in the video's _frames.csv (read when the video is indexed), so the frames are only read if the video
        #has not been indexed (or checked) yet.
        print("Squash vid")
        if dat.wd is None:
            showinfo(title='No video directory',message="Set the video directory first")
            return
        for video_file in list_videos(dat.wd):
            filename = dat.wd +'/' + video_file
            if os.path.exists(squash_path(filename)):
                continue
            index = video_index_for(dat, filename)     #indexing also writes the squashed image
            if index is None:
                print(f"Could not read {video_file} - stopped")
                break
            if not os.path.exists(squash_path(filename)):
                table = read_frame_table(filename)
                if table is None or not write_squash(filename, table, index.nominal_fps):
                    print(f"No squashed image for {video_file} (no frame checks)")
        print("Squashing done")

    def sync_dives_manual(self,dat):
            if not needs_real_data(dat, "Dive time synchronize"):
                return
            if not dat.video_loaded or 'dive_dur' not in dat.df.columns:
                showinfo(title='Dive time synchronize',message= "Please load DATA and VIDEO first and identify DIVES")
                return
            w2 = tk.Toplevel(self)
            w2.title("Dive time synchronize")
            w2.geometry("800x1000")
            def fsynch(self,dat):
                #Find the dive times by subtracting the end frame number from the start
                #Divide by FPS to get back to seconds
                d1diff = np.round(frame_seconds(dat, dat.d1b) - frame_seconds(dat, dat.d1a))
                d2diff = np.round(frame_seconds(dat, dat.d2b) - frame_seconds(dat, dat.d2a))
                d3diff = np.round(frame_seconds(dat, dat.d3b) - frame_seconds(dat, dat.d3a))
                #Save three times to an array
                vid_diff = pd.DataFrame([d1diff,d2diff,d3diff],columns = ["diff"])

                #Try to find these three dives in the TDR data
                dive = dat.df[dat.df['dive_dur'] > 20]
                dive = dive[dive['dive_max_depth'] > 3]

                udives = np.unique(dive['dive_num']) #Find unique dive numbers
                #Loop through the dives and match consecutive dives with with the above vid times
                mdiff_min = 9999 #A holder for the best fit
                d_hold = None
                for d in range(len(udives)-len(vid_diff)+1):
                    d1dur = np.round(dive.loc[dive['dive_num'] == udives[d],'dive_dur']).reset_index()
                    d2dur = np.round(dive.loc[dive['dive_num'] == udives[d+1],'dive_dur']).reset_index()
                    d3dur = np.round(dive.loc[dive['dive_num'] == udives[d+2],'dive_dur']).reset_index()

                    tdrdiff = pd.DataFrame([d1dur.loc[0,'dive_dur'],d2dur.loc[0,'dive_dur'],d3dur.loc[0,'dive_dur']],columns=["diff"])

                    mdiff = np.mean(np.round(np.abs(tdrdiff['diff'].values - vid_diff['diff'].values)))
                    if mdiff < mdiff_min:
                        mdiff_min = mdiff
                        d_hold = d

                #Take the the value with the best fit
                #But reject the result if the time difference is too large
                if d_hold is None or mdiff_min > 3:
                    showinfo("Dive sync ERROR","Can't synch, time difference is too large")
                #Synch the data
                else:
                    #point the IMU to the right point
                    d1time = dive.loc[dive['dive_num'] == udives[d_hold],dat.time_col_string].reset_index()
                    dat.IMU_date = d1time.loc[0,dat.time_col_string]

                    #point the vid to the right point
                    dat.frame = dat.d1a
                    Keyboard_functions.plot_frame(self,dat)
                    #Temporary sync - the user fine-tunes and presses SYNC
                    w2.destroy()
                    preview_sync(dat, "Dive sync SUCCESSFUL", "Sync successful to within about a second.")
                    return

                w2.destroy()

            btn_sync = tk.Button(w2,text = "Video SYNC",command = lambda:fsynch(self,dat))
            btn_sync['state'] = "disabled"
            btn_sync.pack()

            def d1a(self,dat):
                btn_d1a['state'] = "disabled"
                btn_d1b['state'] = "normal"
                dat.d1a = dat.frame
            btn_d1a = tk.Button(w2,text = "Dive 1 START",command = lambda:d1a(self,dat))
            btn_d1a['state'] = "normal"
            btn_d1a.pack()

            def d1b(self,dat):
                btn_d1b['state'] = "disabled"
                btn_d2a['state'] = "normal"
                dat.d1b = dat.frame
            btn_d1b = tk.Button(w2,text = "Dive 1 END",command = lambda:d1b(self,dat))
            btn_d1b['state'] = "disabled"
            btn_d1b.pack()

            def d2a(self,dat):
                btn_d2a['state'] = "disabled"
                btn_d2b['state'] = "normal"
                dat.d2a = dat.frame
            btn_d2a = tk.Button(w2,text = "Dive 2 START",command = lambda:d2a(self,dat))
            btn_d2a['state'] = "disabled"
            btn_d2a.pack()

            def d2b(self,dat):
                btn_d2b['state'] = "disabled"
                btn_d3a['state'] = "normal"
                dat.d2b = dat.frame
            btn_d2b = tk.Button(w2,text = "Dive 2 END",command = lambda:d2b(self,dat))
            btn_d2b['state'] = "disabled"
            btn_d2b.pack()

            def d3a(self,dat):
                btn_d3a['state'] = "disabled"
                btn_d3b['state'] = "normal"
                dat.d3a = dat.frame
            btn_d3a = tk.Button(w2,text = "Dive 3 START",command = lambda:d3a(self,dat))
            btn_d3a['state'] = "disabled"
            btn_d3a.pack()

            def d3b(self,dat):
                btn_d3b['state'] = "disabled"
                btn_sync['state'] = "normal"
                dat.d3b = dat.frame
            btn_d3b = tk.Button(w2,text = "Dive 3 END",command = lambda:d3b(self,dat))
            btn_d3b['state'] = "disabled"
            btn_d3b.pack()

            def dreset(self,dat):
                btn_d1a['state'] = "normal"
                btn_d1b['state'] = "disabled"
                btn_d2a['state'] = "disabled"
                btn_d2b['state'] = "disabled"
                btn_d3a['state'] = "disabled"
                btn_d3b['state'] = "disabled"
                btn_sync['state'] = "disabled"
            btn_dreset = tk.Button(w2,text = "RESET",command = lambda:dreset(self,dat))
            btn_dreset.pack()

            def dclose(self,dat):
                w2.destroy()
            btn_dclose = tk.Button(w2,text = "CANCEL",command = lambda:dclose(self,dat))
            btn_dclose.pack()

    def synch_dives_auto(self,dat):
        #Sync the video with the data by matching the dives seen in the video (squashed image: the image gets
        #darker as the bird dives) to the dives in the data: the pattern of time gaps between the dive starts.
        #This is a temporary sync (preview_sync): the user fine-tunes it and presses SYNC to save it.
        title = 'Sync dives (AUTO)'
        if not needs_real_data(dat, title):
            return
        if not dat.video_loaded:
            showinfo(title=title,message="Load a video first")
            return
        if 'dpoint' not in dat.df.columns or 'dive_dur' not in dat.df.columns:
            showinfo(title=title,message="Find dives first (Functions - Find dives)")
            return
        squash_file = squash_path(dat.vid1)
        if not os.path.exists(squash_file):
            showinfo(title=title,message="Squash the video file first")
            return
        img = cv2.imread(squash_file,1)
        if img is None or img.shape[1] < img.shape[0]:
            showinfo(title=title,message="The squashed image could not be read or its shape seems to be incorrect")
            return

        #Dive starts in the video (frames, timed with the frame index) and in the data (dives longer than 20 s)
        frames, note = squash_dive_starts(img, dat.fps)
        frames = [min(int(f), dat.frame_count - 1) for f in frames]
        video_s = np.array([frame_seconds(dat, f) for f in frames], dtype = float)
        print("Video dive starts (s): " + ", ".join(f"{v:.1f}" for v in video_s) + f"  - {note}")
        if len(frames) < 3:
            showinfo(title=title,message=f"Not enough dives found in the video to match ({note}). "
                                         f"At least 3 dive starts are needed - sync this video manually.")
            return
        dive_times = dat.df.loc[(dat.df['dpoint'] == 1) & (pd.to_numeric(dat.df['dive_dur'], errors = 'coerce') > 20), dat.time_col_string]
        dive_times = dive_times.sort_values().reset_index(drop = True)
        if len(dive_times) < len(frames):
            showinfo(title=title,message=f"Only {len(dive_times)} dives longer than 20 s in the data - not enough to match {len(frames)} video dives")
            return
        t0 = dive_times.iloc[0]
        data_s = (dive_times - t0).dt.total_seconds().values

        m = match_dive_gaps(video_s, data_s)
        print(f"Best match: {m['best']:.2f} s (next best {m['second']:.2f} s)" if m['second'] is not None else f"Best match: {m['best']:.2f} s")
        if not m["ok"]:
            if m["best"] > 3:
                why = f"the best match is {m['best']:.1f} s off on average (at most 3 s is accepted)"
            else:
                why = f"the best match ({m['best']:.1f} s) is not clearly better than the next best ({m['second']:.1f} s)"
            showinfo(title=title,message=f"Could not match the {len(frames)} dives in the video to the data: {why}. Sync this video manually.")
            return
        j = m["j"]
        print("Matched data dives: " + ", ".join(str(t) for t in dive_times.iloc[j:j + len(frames)]))

        #Point the video at the second dive start and the data at the time it matches (averaged over all matched dives)
        dat.frame = int(frames[1])
        Keyboard_functions.plot_frame(self,dat)
        dat.IMU_date = t0 + pd.Timedelta(seconds = m["shift"] + video_s[1])
        print(f"Video frame {dat.frame} = {dat.IMU_date} (mean gap difference {m['best']:.2f} s)")

        #Temporary sync - the user fine-tunes and presses SYNC
        preview_sync(dat, title, f"Sync successful to within about a second ({len(frames)} dives matched, "
                                 f"dive gaps differ by {m['best']:.1f} s on average).")

    def pce_navigate(self,dat):
        #Step through the labelled frames of the current label column, across all videos
        if getattr(dat, "labels", None) is None or dat.wd is None:
            showinfo(title='Navigate events', message="Set the video directory first")
            return
        #Create a new window with options
        wa1 = tk.Toplevel(self)
        wa1.title("Navigate events")
        wa1.geometry("800x1000")
        wa1.attributes('-topmost',True)
        #Close button
        tk.Button(wa1,text = "Close",command = wa1.destroy).pack()

        ann_vars = [] #One tickbox variable per annotation value

        #Function to move to next/previous annotation
        def next_pce(sselect):
            #Read the tick boxes (created from the available annotations)
            temp_ann = [int(var.get()) for var in ann_vars if var.get() > 0]
            if not temp_ann:
                print("Select at least one annotation")
                return
            if not dat.video_loaded:
                print("Load a video first")
                return

            #Labelled frames in video order, then frame order (only the first frame of a run of labels)
            videos = list_videos(dat.wd)
            order = {v: i for i, v in enumerate(videos)}
            lab = dat.labels[(dat.labels["label_col"] == dat.current_label_col) & dat.labels["value"].isin(temp_ann)]
            lab = lab[lab["vid"].isin(order.keys())].copy()
            lab["v_num"] = lab["vid"].map(order)
            lab = lab.sort_values(["v_num", "frame"])
            run_start = (lab["v_num"].diff() != 0) | (lab["frame"].diff() != 1) | (lab["value"].diff() != 0)
            lab = lab[run_start]

            #Where we are now
            here = (order.get(dat.video_name, -1), dat.frame)
            keys = list(zip(lab["v_num"], lab["frame"]))
            if sselect == 'next':
                found = [i for i, k in enumerate(keys) if k > here]
                pick = found[0] if found else None
            else:
                found = [i for i, k in enumerate(keys) if k < here]
                pick = found[-1] if found else None
            print(str(len(found)) + " annotations in that direction")
            if pick is None:
                print("No more annotations in that direction")
                return
            pce_select = lab.iloc[pick]

            #Load its video if it is a different one
            if pce_select.vid != dat.video_name:
                Menu_functions_VIDEO.load_avi(self, dat, dat.wd + "/" + pce_select.vid)
                if dat.video_name != pce_select.vid:
                    return
            print(f"pce_vid: {pce_select.vid}  frame: {pce_select.frame}  label: {pce_select.value}")

            #Jump to the frame
            dat.frame = int(pce_select.frame)
            Keyboard_functions.plot_frame(self,dat)
            try:
                dat.tbar.set(dat.frame)
            except (AttributeError, tk.TclError):
                pass

            #Centre the zoom plot on the frame (if the data is loaded)
            if dat.df_loaded:
                idx = row_at_time(dat, dat.frame_date)
                ipick = dat.df.iloc[idx,dat.time_col]
                dat.sub_min = idx -50
                dat.sub_max = idx + 50
                dat.zoom_ipick = ipick
                dat.zoom_idx = idx
                dat.clamp_window()
                dat.redraw_zoom(green_at = ipick)
                dat.redraw_audio()

            self.update()
            #end next_pce

        #Next/previous buttons
        tk.Button(wa1,text = "Next PCE", command = lambda:next_pce('next')).pack()
        tk.Button(wa1,text = "Previous PCE", command = lambda:next_pce('prev')).pack()

        #Set initial location for tickboxes (listing all available annotations)
        ix = 100
        iy = 50

        tk.Label(wa1, text="Select annotations").place(x = ix, y=0)
        #Loop over all annotations and create a tickbox as well as a variable storing the choices
        values = dat.labels.loc[dat.labels["label_col"] == dat.current_label_col, "value"]
        for i in np.unique(values):
            if i > 0: #We skip 0 annotation
                var = tk.IntVar(wa1, value = 0)
                ann_vars.append(var)
                tk.Checkbutton(wa1, text=str(i),variable=var, onvalue=int(i), offvalue=0 ).place(x = ix, y=iy)
                iy = iy + 50
                #If we reach the end of the window, skip to the next column (should not be neccesary for annotations)
                if iy > 1000:
                    iy = 50
                    ix = ix + 150
        #end pce_navigate

    def check_horison_column(self,dat):
        if "horison_angle" not in dat.df.columns:
            dat.df["horison_angle"] = None

def label_text(value):
    #Annotation value as text, without a trailing ".0" for whole numbers (used for folder names)
    value = float(value)
    return str(int(value)) if value.is_integer() else str(value)

def coco_thin(frames, every):
    #Every n-th frame of each run of consecutive labelled frames (the first frame of a run is always kept)
    frames = np.sort(np.asarray(frames, dtype = int))
    if every <= 1 or len(frames) == 0:
        return frames
    run_start = np.r_[True, np.diff(frames) != 1]
    position = np.arange(len(frames)) - np.maximum.accumulate(np.where(run_start, np.arange(len(frames)), 0))
    return frames[position % every == 0]

def export_coco_dataset(dat, out_dir, category_ids, every = 1, include_unsure = True, progress = None):
    #A COCO dataset of the labelled frames: out_dir/images/*.jpg and out_dir/annotations.json (all videos).
    #Only labels in 'category_ids'; every n-th frame of a labelled stretch; unsure labels left out if asked.
    #progress(done, total) is called per image; return False from it to stop. Returns (n images, n annotations, stopped).
    os.makedirs(out_dir + "/images", exist_ok = True)
    add_categories(dat, zip(dat.labels["label_col"], dat.labels["value"]))
    ids = {(c["label_col"], int(c["code"])): c["id"] for c in dat.scheme["categories"]}
    labels = dat.labels[[ids.get((c, int(v))) in category_ids for c, v in zip(dat.labels["label_col"], dat.labels["value"])]]
    if not include_unsure:
        labels = labels[[not label_meta(dat, v, f, c).get("unsure") for v, f, c in zip(labels["vid"], labels["frame"], labels["label_col"])]]
    plan = []
    for video, lab in labels.groupby("vid", sort = True):
        keep = set()
        for (col, value), g in lab.groupby(["label_col", "value"]):
            keep.update(coco_thin(g["frame"].values, every).tolist())
        plan.append((video, lab[lab["frame"].isin(keep)]))
    total = sum(lab["frame"].nunique() for _, lab in plan)
    images, annotations, done, stopped = [], [], 0, False
    for video, lab in plan:
        file = find_video_file(dat.wd, video)
        if file is None:
            continue
        path = dat.wd + "/" + file
        index = load_index(path)
        if index is None:
            print(f"{video}: not indexed - skipped")
            continue
        v_images, v_anns, info = coco_entries(dat, file, lab)
        cap = cv2.VideoCapture(path)
        new_id = {}
        for im in v_images:
            ok, frame_image = seek_read(cap, index, im["frame"])
            if ok and cv2.imwrite(out_dir + "/" + im["file_name"], frame_image):
                new_id[im["id"]] = len(images) + 1
                images.append(dict(im, id = new_id[im["id"]]))
            else:
                print(f"{video}: frame {im['frame']} could not be read - skipped")
            done += 1
            if progress is not None and progress(done, total) is False:
                stopped = True
                break
        cap.release()
        for ann in v_anns:
            if ann["image_id"] in new_id:
                annotations.append(dict(ann, id = len(annotations) + 1, image_id = new_id[ann["image_id"]]))
        if stopped:
            break
    coco = {"info": {"description": "VANTAGE labelled frames", "vantage_version": VANTAGE_VERSION,
                     "scheme_version": dat.scheme.get("scheme_version"), "date_created": datetime.now(timezone.utc).isoformat(timespec = "seconds"),
                     "every_nth_frame": every, "unsure_included": include_unsure, "complete": not stopped},
            "licenses": [], "categories": coco_categories(dat.scheme, set(category_ids)), "images": images, "annotations": annotations}
    write_json(out_dir + "/annotations.json", coco)
    return len(images), len(annotations), stopped

class Menu_functions_EXPORT(Data_Frame):
    def export_coco(self,dat):
        #Export a COCO dataset (images + annotations.json) of the labelled frames, for deep learning models
        if dat.wd is None or getattr(dat, "labels", None) is None or len(dat.labels) == 0:
            showinfo(title = "Export COCO dataset", message = "There are no labels to export (set the video directory and label some frames first)")
            return
        save_frame_labels(dat)          #the COCO files of the videos are up to date first
        add_categories(dat, zip(dat.labels["label_col"], dat.labels["value"]))
        ids = {(c["label_col"], int(c["code"])): c["id"] for c in dat.scheme["categories"]}
        counts = pd.Series([ids[(c, int(v))] for c, v in zip(dat.labels["label_col"], dat.labels["value"])]).value_counts()
        w = tk.Toplevel(self)
        w.title("Export COCO dataset")
        w.attributes('-topmost', True)
        tk.Label(w, text = "Labels to export (number of labelled frames)").grid(row = 0, column = 0, columnspan = 2, sticky = "w", padx = 10, pady = 5)
        chosen = {}
        r = 1
        for cat in sorted(dat.scheme["categories"], key = lambda c: (c["label_col"], int(c["code"]))):
            if cat["id"] not in counts.index:
                continue
            chosen[cat["id"]] = tk.IntVar(w, value = 1)
            tk.Checkbutton(w, text = f"{cat['label_col']} {cat['code']}: {cat['name']} ({counts[cat['id']]})", variable = chosen[cat["id"]]).grid(row = r, column = 0, columnspan = 2, sticky = "w", padx = 20)
            r += 1
        tk.Label(w, text = "Every n-th frame of a labelled stretch").grid(row = r, column = 0, sticky = "e", padx = 10)
        every = tk.Entry(w, width = 6); every.insert(0, "1"); every.grid(row = r, column = 1, sticky = "w")
        unsure = tk.IntVar(w, value = 1)
        tk.Checkbutton(w, text = "Include labels marked unsure", variable = unsure).grid(row = r + 1, column = 0, columnspan = 2, sticky = "w", padx = 10)
        def go():
            try:
                n = max(int(every.get()), 1)
            except ValueError:
                n = 1
            cats = [cid for cid, var in chosen.items() if var.get()]
            include = bool(unsure.get())
            w.destroy()
            if not cats:
                return
            out_dir = fd.askdirectory(title = "Folder for the COCO dataset (images and annotations.json)", initialdir = dat.wd)
            if not out_dir:
                return
            cancelled = []
            pw = tk.Toplevel(self)
            pw.title("Exporting COCO dataset")
            pw.attributes('-topmost', True)
            pw.protocol("WM_DELETE_WINDOW", lambda: cancelled.append(True))
            status = tk.Label(pw, text = "")
            status.pack(padx = 10, pady = 5)
            pb = ttk.Progressbar(pw, orient = 'horizontal', mode = 'determinate', length = 350)
            pb.pack(padx = 10)
            tk.Button(pw, text = "Cancel", command = lambda: cancelled.append(True)).pack(pady = 5)
            def progress(done, total):
                if done % 10 == 0 or done == total:
                    pb['value'] = done / max(total, 1) * 100
                    status.configure(text = f"Image {done} of {total}")
                    self.update()
                return not cancelled
            n_img, n_ann, stopped = export_coco_dataset(dat, out_dir, cats, n, include, progress)
            pw.destroy()
            give_back_focus(self)
            message = f"{n_img} images and {n_ann} labels exported to\n{out_dir}\n\n(images/ and annotations.json)"
            if stopped:
                message = "Export cancelled - the dataset is incomplete.\n\n" + message
            print(message.replace(chr(10), " "))
            showinfo(title = "Export COCO dataset", message = message)
        tk.Button(w, text = "Export", width = 12, command = go).grid(row = r + 2, column = 0, columnspan = 2, pady = 8)

    def export_events(self,dat):
        if dat.video_only:
            #No data file: the labels are only saved on the video frames
            if getattr(dat, "labels", None) is not None and dat.wd is not None and dat.view_only == False:
                save_frame_labels(dat)
            dat.bexported = True
            print("Labels saved in the _frames.csv files (video only - no OUT file)")
            return
        if has_old_out_labels(dat):
            showinfo(title = "Export events", message = "The OUT file of this data is from an older VANTAGE and has not been converted, "
                     "so it is not overwritten.\n\nSet the video directory to convert the project first.")
            return
        pre,ext = os.path.splitext(dat.filename)
        out_file = pre + "_OUT.csv"
        dat.df[dat.current_label_col] = pd.to_numeric(dat.df[dat.current_label_col],errors='coerce')
        label_cols = [col for col in dat.all_label_col if col in dat.df.columns]
        #Frame metrics (brightness etc.) of the video frame at each data row
        skipped = add_frame_metrics(dat)
        if skipped:
            print("No frame metrics for (no start time, index or frame checks yet): " + ", ".join(map(str, skipped)))
        pce_out = dat.df[label_cols + ["vid","frame","vid_time","BEHAV"] + list(FRAME_METRICS)]

        #Create a new window to show a prompt to wait
        wtemp = tk.Toplevel(self)
        wtemp.title("Saving data")
        wtemp.geometry("400x200")
        wtemp.attributes('-topmost',True)
        tk.Label(wtemp, text="Please wait - this may take a while").pack()
        self.update()
        pce_out.to_csv(out_file,index = False)
        #The frame labels are the master copy of the annotations
        if getattr(dat, "labels", None) is not None and dat.wd is not None and dat.view_only == False:
            save_frame_labels(dat)
        wtemp.destroy()
        dat.bexported = True #Set flag
        print("DONE")

    def export_annotated(self,dat):
        #Create a new window with options
        wa1 = tk.Toplevel(self)
        wa1.title("Image export")
        wa1.geometry("800x1000")
        wa1.attributes('-topmost',True)
        #Close button
        tk.Button(wa1,text = "Close",command = wa1.destroy).pack()

        ann_vars = [] #One tickbox variable per annotation value

        #Function to export the annotated frames (all videos, or the current video only)
        def fall(sselect):
            if getattr(dat, "labels", None) is None or dat.wd is None:
                print("Set the video directory first")
                return
            #Check to see which annotations were chosen
            selected = [var.get() for var in ann_vars if var.get()]
            if not selected:
                print("Select at least one annotation")
                return
            temp_ann = [int(s) for s in selected]

            #Create the folders for the images
            for s in selected:
                os.makedirs(dat.wd + "/PCE_images/" + s, exist_ok = True)

            #Labelled frames - all videos, or only the current video
            lab = dat.labels[(dat.labels["label_col"] == dat.current_label_col) & dat.labels["value"].isin(temp_ann)]
            if sselect == 'single':
                if not dat.video_loaded:
                    print("Load a video first")
                    return
                lab = lab[lab["vid"] == dat.video_name]

            print("Exporting images")
            #Check to see if a window (in frames) has been chosen
            win = window.get()
            frames_out = [] #(video, frame, label)
            for vid_value, frame, label in zip(lab["vid"], lab["frame"], lab["value"]):
                first, last = frame, frame
                if win > 1:
                    #Export frames before and/or after the annotation
                    if (dat.bpre.get() == 1) and  (dat.bpost.get() == 1):
                        first, last = frame-win, frame+win
                    elif dat.bpre.get() == 1:
                        first, last = frame-win, frame
                    elif dat.bpost.get() ==1:
                        first, last = frame, frame+win
                    #Revert to single image if before/after not specified
                    else:
                        print("Please select -before- and/or -after- if you want a window")
                frames_out.extend((vid_value, f, label) for f in range(max(first, 0), last+1))
            frames_out = list(dict.fromkeys(frames_out))

            #Print the number of annotations found
            print(str(len(frames_out)) + " annotated frames found")
            #Prompt user to make sure
            res = tk.messagebox.askyesno("Export images",str(len(frames_out)) + " annotated frames found. "+"This may take some time. Continue?")
            if res:
                caps = {}
                for vid_value, frame, label in sorted(frames_out):
                    vid_full = find_video_file(dat.wd, vid_value)
                    if vid_full is None:
                        print("video not found: " + str(vid_value))
                        continue
                    if vid_full not in caps:
                        for cap in caps.values():
                            cap[0].release()
                        caps = {vid_full: (cv2.VideoCapture(dat.wd + "/" + vid_full), video_index_for(dat, dat.wd + "/" + vid_full))}
                    cap, index = caps[vid_full]
                    if index is None or frame >= index.n_frames:
                        continue
                    s, image = seek_read(cap, index, frame)
                    filename = dat.wd +  "/PCE_images/" + label_text(label) + "/" + str(vid_value) + "-" + str(frame) + ".jpg"
                    if s:
                        cv2.imwrite(filename, image)
                        print(filename)
                    else:
                        print("can't write" + filename)
                for cap in caps.values():
                    cap[0].release()
                print("Done Exporting")

        tk.Button(wa1,text = "Export ALL", command = lambda:fall('all')).pack()
        tk.Button(wa1,text = "Export current", command = lambda:fall('single')).pack()

        #Set initial location for tickboxes (listing all available annotations)
        ix = 100
        iy = 50

        tk.Label(wa1, text="Select annotations").place(x = ix, y=0)
        #Loop over all annotations and create a tickbox as well as a variable storing the choices
        all_values = dat.labels.loc[dat.labels["label_col"] == dat.current_label_col, "value"] if getattr(dat, "labels", None) is not None else []
        for i in np.unique(all_values):
            if i > 0: #We skip 0 annotation
                var = tk.StringVar(wa1, value = "")
                ann_vars.append(var)
                tk.Checkbutton(wa1, text=label_text(i),variable=var, onvalue=label_text(i), offvalue="" ).place(x = ix, y=iy)
                iy = iy + 50
                #If we reach the end of the window, skip to the next column (should not be neccesary for annotations)
                if iy > 1000:
                    iy = 50
                    ix = ix + 150

        #Create slider to select window (OPTIONAL choice)
        iy = iy + 50
        tk.Label(wa1, text="Select window (frames)").place(x = ix, y=iy)
        iy = iy + 25
        window = tk.Scale(wa1, from_=1, to=25, orient="horizontal")
        window.place(x = ix, y=iy)

        #Create buttons to select wether to export the window, prior to and/or after
        dat.bpre = tk.IntVar()
        iy = iy + 50
        tk.Checkbutton(wa1, text="Before event",variable=dat.bpre , onvalue=1, offvalue=0).place(x = ix, y=iy)

        dat.bpost = tk.IntVar()
        iy = iy + 50
        tk.Checkbutton(wa1, text="After event",variable=dat.bpost, onvalue=1, offvalue=0).place(x = ix, y=iy)

    def export_yolo(self,dat):
        #Loop through all the videos and export the frames (during dives) where the YOLO model finds objects
        if dat.yolo_loaded != 1:
            showinfo(title='YOLO', message="Please load your preferred YOLO model first")
            return
        if dat.wd is None or "dive" not in dat.df.columns:
            showinfo(title='YOLO', message="Set the video directory and find dives first")
            return
        print("YOLO predicting in progress...")
        dat.byolo = True #Flag to say we are busy with the yolo model
        #Loop through all the video files
        for video_file in list_videos(dat.wd):
            if dat.byolo == False:
                break
            if vt_row(dat, video_file) is None:
                print(f"{video_file} is not in the video table - skipped")
                continue
            filename = dat.wd +'/' + video_file
            print(filename)
            index = video_index_for(dat, filename)
            if index is None or index.n_frames == 0:
                print(f"Could not read {video_file} - skipped")
                continue
            #Get the video start time (confirmed once per video)
            cam_start = confirm_video_start(self, dat, video_file, filename, index)
            if cam_start is None:
                print(f"{video_file} skipped - start time not confirmed")
                continue
            dat.cam_start = cam_start
            dat.vid_last_date = cam_start.timestamp()
            dat.vid1 = filename
            dat.video_name = video_file
            dat.vid = cv2.VideoCapture(dat.vid1)
            dat.vindex = index
            dat.fps = index.fps
            dat.frame_count = index.n_frames
            resolve_video_start(dat, video_file)
            dat.frame = 0
            dat.frame_date=dat.vid_start_date

            #First check if there are any dives
            last_row = len(dat.df) - 1
            dat.vid_idx_start = row_at_time(dat, dat.vid_start_date)
            dat.vid_idx_end = min(dat.vid_idx_start + int(index.duration*dat.frequency), last_row)
            self.update()
            if not (dat.df['dive'].iloc[dat.vid_idx_start:dat.vid_idx_end] == 1).any():
                print("no dives present")
                continue

            #Create a new window to show a progress bar and cancel button
            w2 = tk.Toplevel(self)
            w2.title("YOLO predicting")
            w2.geometry("400x200")
            tk.Label(w2, text="Please wait - this may take a while").pack()
            tk.Label(w2, text=video_file).pack()
            def fcancel():
                print("YOLO model cancelled")
                dat.byolo = False
            w2.protocol("WM_DELETE_WINDOW", fcancel)
            #Place a cancel button
            tk.Button(w2,text = "Cancel",command = fcancel).pack()

            #Initiate the progress bar
            pb = ttk.Progressbar(w2, orient='horizontal', mode='determinate', length=350)
            pb.pack()

            dat.frame = 0
            dat.vid.set(cv2.CAP_PROP_POS_FRAMES, 0)

            while True:
                #Update the progress bar
                pb['value'] = (dat.frame/dat.frame_count)*100
                self.update()

                # Read a frame from the video
                ret, image = dat.vid.read()
                #Get the frame date and time
                frame_date = dat.vid_start_date + timedelta(seconds = frame_seconds(dat, dat.frame))
                #Get the closest point matching from the dataframe
                idx = row_at_time(dat, frame_date)
                #Check if a dive is present
                bdive = dat.df.iloc[idx,dat.df.columns.get_loc("dive")] #This will be a 0 or a 1

                #Only continue if in a dive
                if bdive and ret:
                    print(dat.frame)
                    #Predict on the frame using the loaded model
                    yolo_predict = dat.yolo_model.predict(image,
                    conf = 0.3,
                    iou = 0.6,
                    nms = True,
                    max_det = 50,
                    seed = 42,
                    verbose=False)

                    #Read the results
                    model_result = yolo_predict[0]

                    #Find all the bounding boxes (normalised x, y, width, height)
                    bboxes2 = model_result.boxes.xywhn.tolist()
                    out_list = [[0] + list(bb) for bb in bboxes2]

                    #Save the frame and its labels when there are more than two detections
                    if len(out_list) > 2:
                        #Output file name starts with the deployment folder (two folders above the video)
                        fn_base = os.path.normpath(str(dat.vid1))
                        deployment = os.path.basename(os.path.dirname(os.path.dirname(fn_base)))
                        fn_mod = os.path.dirname(fn_base) + "/" + deployment.zfill(2) + "_" + os.path.basename(fn_base)

                        fn = fn_mod + "_" + str(dat.frame)
                        cv2.imwrite(fn+ "_0.jpg", image)
                        # Writing the list to a space-delimited file (YOLO label format)
                        with open(fn+ "_0.txt", 'w') as file:
                            for row in out_list:
                                file.write(' '.join(map(str, row)) + '\n')

                if (dat.frame >= dat.frame_count - 1) or (dat.byolo == False):
                    print("end of video")
                    break
                dat.frame += 1

            w2.destroy()
            print("YOLO images exported for " + video_file)

class Menu_functions_ANNOTATE(Data_Frame):
    def label_names(self,dat):
        #Edit the names and descriptions of the labels (label_scheme.json of the video folder)
        if dat.wd is None:
            showinfo(title = "Label names", message = "Set the video directory first")
            return
        if getattr(dat, "scheme", None) is None:
            dat.scheme = load_scheme(dat.wd)
        if getattr(dat, "labels", None) is not None and len(dat.labels):
            add_categories(dat, zip(dat.labels["label_col"], dat.labels["value"]))
        if not dat.scheme["categories"]:
            showinfo(title = "Label names", message = "There are no labels yet")
            return
        w = tk.Toplevel(self)
        w.title(f"Label names (scheme version {dat.scheme.get('scheme_version')})")
        w.attributes('-topmost', True)
        for c, text in enumerate(("Column", "Code", "Name", "Description")):
            tk.Label(w, text = text, font = ("TkDefaultFont", 9, "bold")).grid(row = 0, column = c, padx = 5, sticky = "w")
        entries = []
        for r, cat in enumerate(sorted(dat.scheme["categories"], key = lambda c: (c["label_col"], int(c["code"]))), start = 1):
            tk.Label(w, text = cat["label_col"]).grid(row = r, column = 0, padx = 5, sticky = "w")
            tk.Label(w, text = str(cat["code"])).grid(row = r, column = 1, padx = 5)
            name = tk.Entry(w, width = 30); name.insert(0, cat["name"]); name.grid(row = r, column = 2, padx = 5)
            desc = tk.Entry(w, width = 50); desc.insert(0, cat.get("description", "")); desc.grid(row = r, column = 3, padx = 5)
            entries.append((cat, name, desc))
        def save():
            changed = False
            for cat, name, desc in entries:
                new = (name.get().strip() or f"{cat['label_col']} {cat['code']}", desc.get().strip())
                if new != (cat["name"], cat.get("description", "")):
                    cat["name"], cat["description"] = new
                    changed = True
            w.destroy()
            if changed:
                dat.scheme["scheme_version"] = int(dat.scheme.get("scheme_version", 0)) + 1
                save_scheme(dat, dat.scheme)
                #The COCO files carry the names
                if getattr(dat, "labels", None) is not None:
                    for video in sorted(set(dat.labels["vid"])):
                        write_video_coco(dat, video)
                print(f"Label names saved (scheme version {dat.scheme['scheme_version']})")
        tk.Button(w, text = "Save", width = 12, command = save).grid(row = len(entries) + 1, column = 0, columnspan = 4, pady = 8)

    def change_observer(self,dat):
        name = get_observer(dat, change = True)
        print(f"Observer: {name}")

    def import_out_labels(self,dat):
        #Move the labels of an OUT file (labels on the data rows, from an older VANTAGE) onto the video frames.
        #The OUT file must belong to the loaded data (same number of rows). Done once: the file is renamed after.
        if not needs_real_data(dat, "Import labels from OUT file"):
            return
        if not dat.df_loaded:
            showinfo(title = "Import labels from OUT file", message = "Load the data first")
            return
        if dat.wd is None or not hasattr(dat, "vt") or getattr(dat, "labels", None) is None:
            showinfo(title = "Import labels from OUT file", message = "Set the video directory first")
            return
        pre, ext = os.path.splitext(dat.filename)
        filename = fd.askopenfilename(title = "Choose an OUT file with labels", initialdir = os.path.dirname(dat.filename),
                                      initialfile = os.path.basename(pre + "_OUT.csv"),
                                      filetypes = (('csv files', '*.csv'), ('All files', '*.*')))
        if not filename:
            return
        try:
            out = pd.read_csv(filename, low_memory = False)
        except (OSError, ValueError) as e:
            showinfo(title = "Import labels from OUT file", message = f"Could not read {os.path.basename(filename)}: {e}")
            return
        if len(out) != len(dat.df):
            showinfo(title = "Import labels from OUT file",
                     message = f"{os.path.basename(filename)} has {len(out)} rows, the loaded data has {len(dat.df)}. "
                               f"An OUT file holds one row per data row, so it must belong to the loaded data.")
            return
        cols = out_label_columns(out)
        counts = {c: int((pd.to_numeric(out[c], errors = 'coerce').fillna(0) != 0).sum()) for c in cols}
        counts = {c: n for c, n in counts.items() if n}
        if not counts:
            showinfo(title = "Import labels from OUT file", message = f"{os.path.basename(filename)} has no labels")
            return
        listing = "\n".join(f"{c}: {n} labelled rows" for c, n in counts.items())
        if not tk.messagebox.askyesno("Import labels from OUT file",
                                      f"Move these labels onto the video frames?\n\n{listing}\n\n"
                                      f"The file is kept, renamed with _old, so it is only converted once."):
            return
        done, message = convert_out_labels(dat, out, filename)
        print(message)
        showinfo(title = "Labels imported" if done else "Labels not imported", message = message)
        if done:
            rebuild_labels(dat)
            try:
                dat.redraw_zoom()
            except AttributeError:
                pass

    def choose_annotation_col(self,dat):
        wtemp = tk.Toplevel(self)
        wtemp.title("Please select the Annotation column")
        wtemp.geometry("600x400")
        wtemp.attributes('-topmost',True)
        tk.Label(wtemp, text="New column name:").pack(padx=10, pady=5)
        entry = tk.Entry(wtemp)
        entry.pack(padx=10, pady=5)

        #Function when the "Apply button is pressed"
        def tapply():
            col_name = entry.get().strip()

            if not col_name:
                tk.messagebox.showwarning("Invalid", "Column name cannot be empty")
                return

            if col_name in dat.df.columns:
                tk.messagebox.showwarning("Exists", f"Column '{col_name}' already exists")
            else:
                # Create new column with default value 0
                dat.df[col_name] = 0
            dat.current_label_col = col_name
            if col_name not in dat.all_label_col:
                dat.all_label_col.append(col_name)
                print("New label column: " + str(col_name) + " added")
            print(dat.all_label_col)

            wtemp.destroy()

        #Create the button and add the
        tk.Button(wtemp, text="Apply", command=tapply).pack(pady=10)

    def selection_warning(self,dat):
        #Check which option is chosen from the menu and print the approriate warning
        if dat.annotate_selection.get():
            showinfo(title='Annotate method',message='Annotation will be made BETWEEN SELECTED points')
        else:
            showinfo(title='Annotate method',message='Annotation will be made on SINGLE points')

    def import_boris(self,dat):
        #########################################################################
        # Import behaviour labels from a BORIS export (csv) as frame labels    #
        # in the label column (current_label_col, PCE by default).             #
        # - START/STOP behaviours label every frame between the start and stop #
        # - POINT behaviours label a single frame and overwrite START/STOP     #
        # BORIS behaviours are text, the label column is numeric, so each      #
        # behaviour gets a number (set by the user, saved for next time).      #
        # Labels are on frames, so videos do not have to be synced first.     #
        #########################################################################
        if not dat.df_loaded:
            showinfo(title='Import BORIS labels', message="Load the data or a video first")
            return
        if dat.wd is None or not hasattr(dat, "vt") or getattr(dat, "labels", None) is None:
            showinfo(title='Import BORIS labels', message="Set the video directory first")
            return

        filename = fd.askopenfilename(title='Choose a BORIS export file',
                                      filetypes=(('csv files', '*.csv'),('All files', '*.*')))
        if not filename:
            return
        boris = pd.read_csv(filename, low_memory = False)

        #Find the columns (case-insensitive, either spelling of behaviour)
        lookup = {str(c).strip().lower(): c for c in boris.columns}
        def find_col(*names):
            for name in names:
                if name.lower() in lookup:
                    return lookup[name.lower()]
            return None
        col_beh = find_col("Behavior", "Behaviour")
        col_type = find_col("Behavior type", "Behaviour type")
        col_frame = find_col("Image index")
        col_media = find_col("Media file name", "Media file")
        col_source = find_col("Source")
        col_time = find_col("Time")
        col_obs = find_col("Observation id")
        col_subject = find_col("Subject")
        missing = [name for name, col in (("Behavior", col_beh), ("Behavior type", col_type), ("Image index", col_frame)) if col is None]
        if col_media is None and col_source is None:
            missing.append("Media file name / Source")
        if missing:
            showinfo(title='Import BORIS labels', message="Column(s) not found in the file: " + ", ".join(missing))
            return

        #Video of each event: 'Media file name', or 'Source' when it names a single video
        #(in BORIS exports 'Source' usually lists every video of the observation)
        videos = list_videos(dat.wd)
        by_stem = {os.path.splitext(v)[0]: v for v in videos}
        def match_video(value):
            if pd.isna(value):
                return None
            value = str(value)
            if value.lower().startswith("player #"):
                value = value.split(":", 1)[1]
            parts = [p.strip() for p in value.split(";") if p.strip()]
            if len(parts) != 1:
                return None
            name = parts[0].replace("\\", "/").split("/")[-1]
            return name if name in videos else by_stem.get(os.path.splitext(name)[0])
        boris["_video"] = None
        for col in (col_media, col_source):
            if col is not None:
                todo = boris["_video"].isna()
                boris.loc[todo, "_video"] = boris.loc[todo, col].map(match_video)
        boris["_type"] = boris[col_type].astype(str).str.strip().str.upper()
        boris["_behaviour"] = boris[col_beh].astype(str).str.strip()
        boris["_frame"] = pd.to_numeric(boris[col_frame], errors='coerce')

        #Names of videos in the file that are not in the video directory
        unmatched_names = set()
        for col in (col_media,) if col_media is not None else (col_source,):
            for value in boris.loc[boris["_video"].isna(), col].dropna().astype(str):
                unmatched_names.add(value.replace("\\", "/").split("/")[-1])

        #Frame index of every matched video (built if needed)
        print("Reading video frame indexes...")
        self.update()
        indexes = {}
        for v in sorted(set(boris["_video"].dropna())):
            index = video_index_for(dat, dat.wd + "/" + v)
            if index is not None:
                indexes[v] = index

        usable = boris["_video"].isin(list(indexes.keys())) & boris["_frame"].notna() & boris["_type"].isin(["START", "STOP", "POINT"])
        ev = boris[usable].copy()
        ev["_frame"] = ev["_frame"].astype(int)
        #Frames past the end of the video (e.g. a different frame count in BORIS) cannot be labelled
        ev["_inside"] = [0 <= f < indexes[v].n_frames for v, f in zip(ev["_video"], ev["_frame"])]
        n_skipped = int((~usable).sum())

        #Behaviours and how many events of each
        behaviours = []
        for name, g in ev.groupby("_behaviour", sort = True):
            kind = "point" if (g["_type"] == "POINT").all() else "state" if not (g["_type"] == "POINT").any() else "mixed"
            n = int((g["_type"] == "POINT").sum() + (g["_type"] == "START").sum())
            behaviours.append((name, kind, n))
        if not behaviours:
            showinfo(title='Import BORIS labels', message="No events could be matched to the videos in the video directory")
            return

        #Codes: saved from a previous import of this data, otherwise numbered 1, 2, 3...
        pre, ext = os.path.splitext(dat.filename)
        codes_file = (dat.wd + "/BORIS_codes.csv") if dat.video_only else (pre + "_BORIS_codes.csv")
        saved = {}
        if os.path.exists(codes_file):
            try:
                saved_df = pd.read_csv(codes_file)
                saved = dict(zip(saved_df["behaviour"].astype(str), saved_df["code"].astype(int)))
            except (OSError, ValueError, KeyError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
                print(f"Could not read {os.path.basename(codes_file)} ({e}) - behaviours are numbered again")
                saved = {}
        next_code = max([0] + list(saved.values())) + 1
        defaults = {}
        for name, kind, n in behaviours:
            if name in saved:
                defaults[name] = saved[name]
            else:
                defaults[name] = next_code
                next_code += 1

        summary = (f"{len(ev)} events in {ev['_video'].nunique()} videos will be imported into column '{dat.current_label_col}' (as frame labels).")
        if n_skipped:
            summary += f"\n{n_skipped} events skipped (video not in the video directory or no frame number)."
        if unmatched_names:
            summary += "\nVideos not found: " + ", ".join(sorted(unmatched_names)[:6]) + (" ..." if len(unmatched_names) > 6 else "")

        codes = ask_boris_codes(self, behaviours, defaults, summary, dat.current_label_col)
        if codes is None:
            print("BORIS import cancelled")
            return
        if dat.view_only == False:
            pd.DataFrame({"behaviour": list(codes.keys()), "code": list(codes.values())}).to_csv(codes_file, index = False)

        #START/STOP: pair each START with the next STOP of the same behaviour (in observation order)
        sort_cols = [c for c in (col_obs, col_time) if c is not None] or ["_frame"]
        states = ev[ev["_type"].isin(["START", "STOP"])].sort_values(sort_cols + ["_frame"], kind = "stable")
        group_cols = [c for c in (col_obs, col_subject) if c is not None] + ["_behaviour"]
        windows = []        #(video, first frame, last frame, code)
        n_unpaired = 0
        n_outside = 0
        for key, g in states.groupby(group_cols, dropna = False, sort = False):
            name = g["_behaviour"].iloc[0]
            open_event = None
            for _, e in g.iterrows():
                if e["_type"] == "START":
                    if open_event is not None:
                        n_unpaired += 1
                    open_event = e
                elif open_event is None:
                    n_unpaired += 1
                else:
                    if open_event["_video"] != e["_video"]:
                        n_unpaired += 2 #START and STOP in different videos
                    elif not (open_event["_inside"] and e["_inside"]):
                        n_outside += 1
                    elif codes[name] > 0:
                        windows.append((e["_video"], int(open_event["_frame"]), int(e["_frame"]), codes[name]))
                    open_event = None
            if open_event is not None:
                n_unpaired += 1

        #Write the windows in frame order (a window that starts later overwrites an overlap)
        col = dat.current_label_col
        labels = dat.labels
        for video, first, last, code in sorted(windows, key = lambda w: (w[0], min(w[1], w[2]))):
            first, last = min(first, last), max(first, last)
            frames = np.arange(first, last + 1)
            labels = set_labels(labels, video, frames, indexes[video].times[frames], col, code)

        #POINT events overwrite the START/STOP labels
        points = ev[ev["_type"] == "POINT"]
        point_codes = points["_behaviour"].map(codes)
        inside = points["_inside"] & (point_codes > 0)
        n_outside += int(((~points["_inside"]) & (point_codes > 0)).sum())
        for video, frame, code in zip(points.loc[inside, "_video"], points.loc[inside, "_frame"], point_codes[inside]):
            labels = set_labels(labels, video, [frame], [indexes[video].times[frame]], col, int(code))
        old = set(zip(dat.labels["vid"], dat.labels["frame"].astype(int), dat.labels["label_col"], dat.labels["value"].astype(int)))
        dat.labels = labels
        #Metadata and category names (the BORIS behaviours) of the imported labels
        names = {}
        for behaviour, code in codes.items():
            if code > 0:
                names[(col, int(code))] = behaviour if (col, int(code)) not in names else names[(col, int(code))] + " / " + behaviour
        add_categories(dat, names.keys(), names = names)
        source = f"BORIS: {os.path.basename(filename)}"
        imported = labels[[c == col and (v, int(fr), c, int(x)) not in old for v, fr, c, x in zip(labels["vid"], labels["frame"], labels["label_col"], labels["value"])]]
        for (video, value), group in imported.groupby(["vid", "value"]):
            note_labels(dat, video, group["frame"].values, col, value, source)
        rebuild_labels(dat, [col])

        dat.bexported = False #New labels have not been exported yet
        if dat.current_label_col not in dat.all_label_col:
            dat.all_label_col.append(dat.current_label_col)

        report = (f"Imported {len(windows)} START/STOP periods and {int(inside.sum())} POINT events into '{dat.current_label_col}'.")
        if n_unpaired:
            report += f"\n{n_unpaired} START/STOP events without a partner were skipped."
        if n_outside:
            report += f"\n{n_outside} events have a frame number outside the video and were skipped."
        report += "\n\nCodes: " + ", ".join(f"{code} = {name}" for name, code in codes.items() if code > 0)
        print(report)
        showinfo(title='Import BORIS labels', message=report)
        try:
            dat.redraw_zoom()
        except AttributeError: #Nothing plotted yet
            pass

class Menu_functions_CHEATSHEETS(Data_Frame):
    def view_data(self,dat):
        #Open an analysed dataset: a folder with a data sub-folder (1st alphabetically, holding the
        #data file and its _OUT file) and a video sub-folder (2nd, holding the videos and their _frames.csv files)
        foldername = fd.askdirectory(title = "Choose a folder containing all the analysed data")
        if not foldername:
            return
        print("Folder path: " + foldername)
        #Check folder structure to check if all is OK
        folders = sorted(f for f in os.listdir(foldername) if os.path.isdir(os.path.join(foldername, f)))
        bvalid = True #Flag to see if we can continue
        if len(folders) < 2:
            bvalid = False
            print("not enough folders")
        else:
            #Check data folder (should be 1st in the folder when sorted alphabetically)
            dfolder = folders[0]
            dpath = foldername + "/" + dfolder
            dfile = None #Placeholder for datafile

            #Find the OUT file and the data file with the same prefix
            for out_path in glob.glob(dpath + '/*OUT.csv'):
                candidate = os.path.basename(out_path).split("_OUT")[0] + ".csv"
                if os.path.exists(dpath + "/" + candidate):
                    dfile = candidate
            if dfile is None:
                bvalid = False
                print("data files missing")

            #Check video folder
            vfolder = folders[1]
            vpath = foldername + "/" + vfolder
            videos = list_videos(vpath)
            if not videos:
                bvalid = False
                print("video files missing")
            #At least one video must have been synced (saved in its _frames.csv, or in an older vt.csv)
            if not os.path.exists(vpath + "/vt.csv") and not (clip_table(vpath)["set"] == 1).any():
                bvalid = False
                print("Video not synched to IMU")

        if bvalid:
            dat.view_only = True #Set to view only mode

            dat.filename = dpath + "/" + dfile
            dat.wd = vpath
            dat.vid1 = dat.wd + "/" + videos[0]
            #Load and plot the data (the OUT file is loaded with it)
            print("loading data")
            Menu_functions_FILE.load_csv(self,dat)
            #Load video
            print("saving wd")
            Menu_functions_VIDEO.save_wd(dat)
            print("loading avi")
            Menu_functions_VIDEO.load_avi(self,dat)

            dat.view_only = False #Comment out this line if view_only should be used

            #Plot audio
            Menu_functions_PLOT.plot_audio(self,dat)
        else:
            print("Data structure not correct")
            showinfo(title='ERROR',message='Folder structure not correct')

    def vid_control(self,dat):
        w3 = tk.Toplevel(self)
        w3.title("Video controls")
        w3.geometry("800x1000")
        w3.attributes('-topmost',True)

        dat.btn_play = tk.Button(w3,text  = "PLAY/PAUSE ( -p- )", command=lambda:Keyboard_functions.vid_play(self,dat))
        dat.btn_play.pack()
        dat.btn_play = tk.Button(w3,text  = "REWIND ( -r- )", command=lambda:Keyboard_functions.vid_rewind(self,dat))
        dat.btn_play.pack()
        dat.btn_fwd = tk.Button(w3,text  = "Frame FWD ->> ( -n- )", command=lambda:Keyboard_functions.frame_fwd(self,dat))
        dat.btn_fwd.pack()
        dat.btn_bkwd = tk.Button(w3,text  = "Frame <<- BKWD ( -b- )", command=lambda:Keyboard_functions.frame_bkwd(self,dat))
        dat.btn_bkwd.pack()
        dat.btn_jump = tk.Button(w3,text  = "Skip video to selected point ( -j- )", command=lambda:Keyboard_functions.jump_frame(self,dat))
        dat.btn_jump.pack()
        tk.Label(w3, text = "Label the frame: 0-9 and F1-F9 (0 removes the label)\nMark the label of this frame unsure / sure ( -u- )").pack(pady = 5)

        tk.Button(w3,text = "Close",command = w3.destroy).pack()

    def analysis_seq(self,dat):
        w4 = tk.Toplevel(self)
        w4.title("Analysis cheatsheet")
        w4.geometry("400x400")
        w4.wm_transient(self)

        dat.btn_1 = tk.Button(w4,text = "1a. Load data", command=lambda:Menu_functions_FILE.load_csv(self,dat) )
        dat.btn_1.pack()
        if dat.df_loaded:
            dat.btn_1['state'] = "disabled"
        dat.btn_2 = tk.Button(w4,text = "1b. Load OUT file (optional)", command=lambda:Menu_functions_FILE.load_csv(self,dat) )
        dat.btn_2.pack()
        if dat.out_file_loaded:
            dat.btn_2['state'] = "disabled"
        dat.btn_3 = tk.Button(w4,text = "2. Plot data", command=lambda:Menu_functions_PLOT.plot_dat(self,dat))
        dat.btn_3.pack()
        if dat.out_file_loaded:
            dat.btn_3['state'] = "disabled"
        dat.btn_4 = tk.Button(w4,text = "3a. Set Video directory", command=lambda:Menu_functions_VIDEO.save_wd(dat))
        dat.btn_4.pack()
        if dat.out_file_loaded:
            dat.btn_4['state'] = "disabled"
        dat.btn_5 = tk.Button(w4,text = "3b. Load video", command=lambda:Menu_functions_VIDEO.load_avi(self,dat))
        dat.btn_5.pack()
        if dat.out_file_loaded:
            dat.btn_5['state'] = "disabled"
        tk.Button(w4,text = "Close",command = w4.destroy).pack()

class Menu_functions_MODEL(Data_Frame):
    def model_YOLO(self,dat):
        file_types = (('pt files', '*.pt'),('All files', '*.*'))
        yolo_file = fd.askopenfilename(
                    title='Open a file',
                    filetypes=file_types)
        if not yolo_file:
            return

        print("LOADING YOLO model.... " + yolo_file)
        try:
            dat.yolo_model = YOLO(yolo_file)
            dat.yolo_loaded = 1
            print("SUCCESSFULLY LOADED YOLO MODEL")
        except Exception as e: #Includes ultralytics not being installed (YOLO is then undefined)
            print("YOLO model FAILED:", e)

    def run_YOLO(self,dat):
        if not needs_real_data(dat, "Predict with YOLO"):
            return

        #Check if the YOLO model is loaded
        if dat.yolo_loaded != 1:
            showinfo(title='YOLO', message="Please load your preferred YOLO model first")
            return
        if not dat.video_loaded:
            showinfo(title='YOLO', message="Please load a video first")
            return

        #assign columns to the dataframe
        col_select = ["Krill","Penguin","Head"]
        for col in col_select:
            if col not in dat.df:
                dat.df[col] = 0

        #File where the predictions are saved
        pre,ext = os.path.splitext(dat.filename)
        out_file = pre + "_YOLO.csv"

        #Choose the column where the YOLO predictions will be saved
        dat.yolo_col = ask_column(self, "Please select the output column for the YOLO predictions", col_select)
        if dat.yolo_col is None:
            return
        print(f'{dat.yolo_col} - Selected')

        print("Running YOLO model")
        dat.byolo = True #Flag to say we are busy with the yolo model

        ##################################
        #For running the loaded video only
        ##################################

        #Create a new window to show a progress bar and cancel button
        w2 = tk.Toplevel(self)
        w2.title("YOLO predicting")
        w2.geometry("400x200")
        tk.Label(w2, text="Please wait - this may take a while").pack()
        def fcancel():
            print("YOLO model cancelled")
            dat.byolo = False
        w2.protocol("WM_DELETE_WINDOW", fcancel)
        #Place a cancel button
        tk.Button(w2,text = "Cancel",command = fcancel).pack()

        #Initiate the progress bar
        pb = ttk.Progressbar(w2, orient='horizontal', mode='determinate', length=350)
        pb.pack()
        #Loop through all the frames and predict while saving the output to the dataframe
        print("YOLO predicting in progress...")
        frame = 0
        dat.vid.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            # Read a frame from the video
            ret, image = dat.vid.read()

            pb['value'] = (frame/dat.frame_count)*100

            #Update the screen
            self.update()

            #Get the time of the frame and the matching row in the data
            frame_date = dat.vid_start_date + timedelta(seconds = frame_seconds(dat, frame))
            idx = row_at_time(dat, frame_date)
            if ret:
                #Predict on the frame using the loaded model
                if dat.yolo_col == "Penguin":
                    yolo_predict = dat.yolo_model.predict(image,
                    conf = 0.3,
                    iou = 0.6,
                    nms = True,
                    max_det = 50,
                    seed = 42,
                    verbose=False)
                elif dat.yolo_col == "Krill":
                    yolo_predict = dat.yolo_model.predict(image,
                    conf = 0.5,
                    verbose=False)
                else: #Head
                    yolo_predict = dat.yolo_model.predict(image,
                    conf = 0.3,
                    iou = 0.3,
                    nms = True,
                    max_det = 1,
                    seed = 42,
                    verbose=False)

                #Read the results
                model_result = yolo_predict[0]

                #Classifier
                if (model_result.probs is not None) and (dat.yolo_col == "Krill"):
                    #Class 0 is krill
                    is_krill = 1 if round(model_result.probs.top1,2) == 0 else 0
                    dat.df.iloc[idx,dat.df.columns.get_loc("Krill")] = is_krill
                #Object detector
                elif (model_result.boxes is not None) and (dat.yolo_col == "Penguin" or dat.yolo_col == "Head"):
                    #Find all the bounding boxes
                    bboxes = model_result.boxes.xyxy.int().tolist()
                    #Extract the probabilities
                    confs =  model_result.boxes.conf.tolist()
                    #Draw the boxes on the image
                    for bb, cf in zip(bboxes, confs):
                        b_x1,b_y1,b_x2,b_y2 =  bb
                        cv2.rectangle(image,(b_x1,b_y1),(b_x2,b_y2), (0, 255, 0), 2)
                        cv2.putText(image, str(cf), (b_x1, b_y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
                    if dat.yolo_col == "Penguin":
                        dat.df.iloc[idx,dat.df.columns.get_loc("Penguin")] = len(bboxes)
                    elif len(bboxes) > 0: #Head - height of the (single) detected head in the image
                        dat.df.iloc[idx,dat.df.columns.get_loc("Head")] = 1-round(bboxes[0][1]/image.shape[0],2)

            if (frame >= dat.frame_count - 1)  or (dat.byolo == False):
                print("end of video")
                break
            frame += 1
        w2.destroy()

        #Save the output
        if dat.view_only == False:
            dat.df.loc[:,col_select].to_csv(out_file,index = False)
            print("YOLO SAVED")

class Button_functions(Data_Frame):
    def next_vid(self,dat):
        Button_functions.step_video(self, dat, 1)

    def prev_vid(self,dat):
        Button_functions.step_video(self, dat, -1)

    def step_video(self, dat, step):
        #Load the next (step = 1) or previous (step = -1) video in the video directory
        if dat.wd is None:
            showinfo(title='No video directory',message="Set the video directory first")
            return
        videos = list_videos(dat.wd)
        if not videos:
            print("No videos in the video directory")
            return

        current = getattr(dat, "video_name", None) if dat.video_loaded else None
        if current in videos:
            i = videos.index(current) + step
        else:
            i = 0 if step > 0 else len(videos) - 1
        if i < 0 or i >= len(videos):
            print("This is the " + ("last" if step > 0 else "first") + " video")
            return

        print(videos[i])
        Menu_functions_VIDEO.load_avi(self, dat, dat.wd + "/" + videos[i])

    def rst_video(self):
        self.frame = 0
    def save_image(self):
        s, self.image = seek_read(self.vid, self.vindex, self.frame)
        filename = str(self.vid1) + "_" + str(self.frame) + ".jpg"
        cv2.imwrite(filename, self.image)
    def save_vid_clip(self):
        #Saving video clip between selected lines (note: called with the data object as 'self')
        frame_start = pd.to_numeric(self.df.iloc[self.dive_min,self.df.columns.get_loc("frame")], errors='coerce') #Marked start point
        frame_end = pd.to_numeric(self.df.iloc[self.dive_max,self.df.columns.get_loc("frame")], errors='coerce') #Marked end point
        if pd.isna(frame_start) or pd.isna(frame_end):
            showinfo(title='Export video clip', message="Mark a start and end point (left and right click on the zoom plot) inside a synced video")
            return
        res = tk.messagebox.askyesno("Export video clip","Continue?")
        if res:

            size = (int(self.vid.get(cv2.CAP_PROP_FRAME_WIDTH)) , int(self.vid.get(cv2.CAP_PROP_FRAME_HEIGHT)) )

            filename = str(self.vid1) + "_" + str(self.frame) + ".mp4"
            result = cv2.VideoWriter(filename,
                                     cv2.VideoWriter_fourcc(*'MJPG'),
                                     self.fps, size,True)
            self.frame = int(frame_start)
            while (self.frame < frame_end):
                self.frame = self.frame + 1
                s, vframe = seek_read(self.vid, self.vindex, self.frame)
                if s:
                    result.write(vframe)
                Keyboard_functions.plot_frame(None, self) #Plot the selected image
            result.release()
            print("Video saved")

    def frame_from_squash(event,self):
        #Function to get frame number from squashed image (note: 'self' is the data object)
        #The squashed image has one pixel column per frame, shown resized to the width of the label
        shown_width = max(event.widget.winfo_width(), 1)
        new_frame = int(event.x / shown_width * self.sq_img.shape[1])
        new_frame = min(max(new_frame, 0), self.frame_count - 1)
        print(f"Squash frame: {new_frame}")

        self.frame = new_frame
        Keyboard_functions.plot_frame(None, self)

    def ann1(self,dat,group = False):
        dat.key = 1
        if not group:
            Button_functions.annotate(self,dat)
    def ann2(self,dat,group = False):
        dat.key = 2
        if not group:
            Button_functions.annotate(self,dat)
    def ann5(self,dat,group = False):
        dat.key = 5
        if not group:
            Button_functions.annotate(self,dat)
    def ann6(self,dat,group = False):
        dat.key = 6
        if not group:
            Button_functions.annotate(self,dat)
    def ann7(self,dat,group = False):
        dat.key = 7
        if not group:
            Button_functions.annotate(self,dat)
    def ann9(self,dat,group = False):
        dat.key = 9
        if not group:
            Button_functions.annotate(self,dat)
    def ann0(self,dat,group = False):
        dat.key = 0
        if not group:
            Button_functions.annotate(self,dat)
    def annGroup(self,dat):
        showinfo("Annotate Selection","Mark the area you want to annotate (Start - left click; End - right click)")
        wtemp = tk.Toplevel(self)
        wtemp.title("Enter label")
        wtemp.geometry("200x200")

        tk.Label(wtemp, text="Annotation").pack()
        entry = tk.Entry(wtemp, width = 25)
        entry.pack()
        def get_entry(self,dat):
            dat.key = entry.get()
            Button_functions.annotate(self,dat,True)
            wtemp.destroy()
        tk.Button(wtemp,text = "Annotate", command = lambda:get_entry(self,dat)).pack()

    def set_time(dat):
        if not dat.video_loaded:
            print("please load video first")
            return
        if not needs_real_data(dat, "Time SYNC"):
            return
        res = tk.messagebox.askyesno("Time SYNC","You are about to sync to time to the chosen point. Proceed?")
        if res:
            apply_sync(dat)

    def annotate(self,dat,group = False):
        #Label video frames (saved in the video's _frames.csv on export). The label column of the data is filled from the frame labels.
        #Check to make sure annotations are numerical
        try:
            value = int(dat.key)
        except (TypeError, ValueError):
            messagebox.showwarning("Annotate", "Annotations must be whole numbers")
            return
        if getattr(dat, "labels", None) is None:
            messagebox.showwarning("Annotate", "Set the video directory and load the data first")
            return
        if dat.annotate_selection.get():
            #Every frame of the current video shown between the marked points (start - left click; end - right click)
            t_first = dat.df.iloc[dat.dive_min, dat.time_col]
            t_last = dat.df.iloc[dat.dive_max, dat.time_col]
            first = frame_at_time(dat, t_first)
            last = frame_at_time(dat, t_last)
            frames = np.arange(first, last + 1)
            frame_times = dat.vid_start_date + pd.to_timedelta([frame_seconds(dat, f) for f in frames], unit = 's')
            frames = frames[(frame_times >= t_first) & (frame_times < t_last)]
            if len(frames) == 0:
                messagebox.showwarning("Annotate", "The marked selection is not inside the current video")
                return
            print(f"Frames {frames[0]}-{frames[-1]} of {dat.video_name} labelled {value}")
        else:
            frames = np.array([dat.frame])
        if value != 0:
            add_categories(dat, [(dat.current_label_col, value)], ask = True)     #a new code gets a name
        observer = get_observer(dat)
        unsure = bool(getattr(dat, "next_unsure", False))
        dat.next_unsure = False
        dat.labels = set_labels(dat.labels, dat.video_name, frames, dat.vindex.times[frames], dat.current_label_col, value)
        note_labels(dat, dat.video_name, frames, dat.current_label_col, value, "key", observer = observer, unsure = unsure)
        if value != 0:
            print(f"Label: {category_name(dat, dat.current_label_col, value)}" + (" (unsure)" if unsure else "") + f" - {observer}")
        dat.bexported = False #Reset the PCE export flag
        rebuild_labels(dat, [dat.current_label_col])

    def toggle_unsure(self,dat):
        #'u': mark the label of the current frame (current label column) as unsure, or back to sure. If the frame
        #has no label, the next label made is marked unsure.
        if getattr(dat, "labels", None) is None:
            return
        here = dat.labels[(dat.labels["vid"] == dat.video_name) & (dat.labels["frame"] == dat.frame) & (dat.labels["label_col"] == dat.current_label_col)]
        if len(here) == 0:
            dat.next_unsure = not getattr(dat, "next_unsure", False)
            print("The next label will be marked UNSURE" if dat.next_unsure else "The next label will be marked sure")
            return
        meta = dict(label_meta(dat, dat.video_name, dat.frame, dat.current_label_col))
        meta["unsure"] = not meta.get("unsure", False)
        dat.label_meta[(dat.video_name, int(dat.frame), dat.current_label_col)] = meta
        dat.__dict__.setdefault("meta_dirty", set()).add(dat.video_name)
        dat.bexported = False
        print(f"Frame {dat.frame}: label {category_name(dat, dat.current_label_col, here['value'].iloc[0])} marked " + ("UNSURE" if meta["unsure"] else "sure"))

class Keyboard_functions(Data_Frame):
    #Keys that work before the video has been synchronised
    KEYS_BEFORE_SYNC = ("s", "space", "r", "Right", "n", "b", "Left", "z", "x", "Shift_L")
    #Annotation keys (F1-F9 are labels 11-19)
    ANNOTATION_KEYS = tuple("0123456789") + tuple(f"F{i}" for i in range(1, 10))

    def key_press(event,self,dat):
        key = event.keysym

        if dat.video_loaded == False and key != "z" and key != "x":
            print("please load video first")
        elif dat.date_set == 0 and key not in Keyboard_functions.KEYS_BEFORE_SYNC:
            print("please synch the video first")
        else:
            if key == "Shift_L":
                print("press left mouse button to mark point for SYNC")
            elif key == "j":
                #jump to selected frame
                Keyboard_functions.jump_frame(self,dat)

            elif key == 's':
                Button_functions.set_time(dat)

            elif key == "u":
                Button_functions.toggle_unsure(self,dat)

            elif key in Keyboard_functions.ANNOTATION_KEYS:
                if key[0] == "F":
                    key = "1" + key[1]
                dat.key = key
                Button_functions.annotate(self,dat)

            elif key == 'y':
                print("axes reset")
                dat.ax_main.cla()
                dat.plot_columns(dat.ax_main, np.arange(0,(dat.nrow),max(1, round(dat.nrow/2000))))
                dat.redraw_main_lines()

            elif key == "space":
                Keyboard_functions.vid_play(self, dat)

            elif key == "r":
                Keyboard_functions.vid_rewind(self, dat)

            elif (key == "Right") or (key == "n"):
                Keyboard_functions.frame_fwd(self,dat)

            elif (key == "Left") or (key == "b"):
                Keyboard_functions.frame_bkwd(self, dat)

            elif key == 'x':
                #Move the zoom window forwards by half its width
                sub_diff = dat.sub_max - dat.sub_min
                dat.sub_max = dat.sub_max + int(sub_diff/2)
                dat.sub_min = dat.sub_min + int(sub_diff/2)
                if dat.sub_max > (dat.nrow - 1):
                    dat.sub_max = dat.nrow - 1
                    dat.sub_min = dat.sub_max - 100
                dat.clamp_window()
                dat.redraw_main_lines()
                dat.redraw_zoom()
                self.update()

            elif key == 'z':
                #Move the zoom window backwards by half its width
                sub_diff = dat.sub_max - dat.sub_min
                dat.sub_max = dat.sub_max - int(sub_diff/2)
                dat.sub_min = dat.sub_min - int(sub_diff/2)
                if dat.sub_max < 100:
                    dat.sub_max = 100
                    dat.sub_min = 0
                dat.clamp_window()
                dat.redraw_main_lines()
                dat.redraw_zoom()
                self.update()
            else:
                print("not a valid option")

    def vid_play(self, dat):
        if dat.playing == False:
            dat.playing = True
            frame_count = dat.frame_count - 1
            while (dat.frame < frame_count and dat.playing == True):
                dat.frame = dat.frame + 1
                Keyboard_functions.plot_frame(self,dat) #Plot the selected image (the data plot follows it)
                self.update()
            dat.tbar.set(dat.frame)
            dat.playing = False
        else:
            dat.playing = False
            self.update()

    def vid_rewind(self,dat):
        if dat.playing == False:
            dat.playing = True
            while (dat.frame > 0 and dat.playing == True):
                dat.frame = dat.frame - 1
                Keyboard_functions.plot_frame(self,dat) #Plot the selected image (the data plot follows it)
                self.update()

            dat.playing = False
        else:
            dat.playing = False
            self.update()

    def frame_fwd(self,dat):
        if dat.frame < dat.frame_count - 1:
            dat.frame = dat.frame + 1
            Keyboard_functions.plot_frame(self,dat)    #the data plot follows the frame (follow_frame)
            dat.redraw_audio(marker = True)

            self.update()

    def frame_bkwd(self,dat):
        if dat.frame > 0:
            dat.frame = dat.frame - 1
            Keyboard_functions.plot_frame(self,dat)    #the data plot follows the frame (follow_frame)
            self.update()

    def jump_frame(self,dat):
        #Jump the video to the point selected in the data (middle click or shift + left click)
        dat.frame = frame_at_time(dat, dat.IMU_date)
        Keyboard_functions.plot_frame(self,dat)

    def plot_frame(self,dat):

        dat.bconfig = False #Reset the config flag

        #Read the frame (checked against the frame index) and get its time from the index
        dat.frame = int(min(max(dat.frame, 0), dat.frame_count - 1))
        s, image = seek_read(dat.vid, dat.vindex, dat.frame)

        if s:

            time = frame_seconds(dat, dat.frame)
            tnow = datetime.utcnow()
            dat.playback_speed = dat.speed_slider.get()
            dat.frame_date = dat.vid_start_date + timedelta(seconds = time)

            #Copythe image to allow YOLO model prediction
            yolo_image = image.copy()

            blur1 = dat.blur1.get()
            if(blur1 % 2 == 0):
                blur1 = blur1 + 1
            blur2 = dat.blur2.get()
            if(blur2 % 2 == 0):
                blur2 = blur2 + 1

            canny1 = dat.canny1.get()
            if(canny1 % 2 == 0):
                canny1 = canny1 + 1
            canny2 = dat.canny2.get()
            if(canny2 % 2 == 0):
                canny2 = canny2 + 1

            if(dat.img_edge.get() ==1):
                image = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                kernel1 = np.ones((1,1), np.uint8)
                er = cv2.erode(image, kernel1, iterations = 20)
                blur = cv2.GaussianBlur(er,(blur1,blur2),0)

                edges = cv2.Canny(blur,dat.canny1.get(),dat.canny2.get(),L2gradient = True)
                edges = cv2.dilate(edges,np.ones((2,2), np.uint8),iterations = 2)
                edges = cv2.erode(edges,np.ones((2,2), np.uint8),iterations = 2)

                di = cv2.dilate(edges,np.ones((3,3), np.uint8),iterations = 2)

                edges2 = cv2.Canny(di,dat.canny1.get(),dat.canny2.get(),L2gradient = True)

                image = edges2

            elif(dat.img_th.get() == 1):
                image = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                kernel1 = np.ones((1,1), np.uint8)
                er = cv2.erode(image, kernel1, iterations = 20)
                blur = cv2.GaussianBlur(er,(blur1,blur2),0)
                ret3,th3 =  cv2.threshold(blur,canny1,canny2,cv2.THRESH_BINARY_INV)
                image = th3
            elif(dat.img_blur.get() ==1):
                image = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                kernel1 = np.ones((1,1), np.uint8)
                er = cv2.erode(image, kernel1, iterations = 20)
                blur = cv2.GaussianBlur(er,(blur1,blur2),0)
                image = blur
            elif(dat.img_bright.get() == 1):
                yuv_image = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
                # Equalize the histogram of the Y channel (luma)
                y, u, v = cv2.split(yuv_image)
                y = cv2.equalizeHist(y)

                # Merge the equalized Y channel back with the U and V channels
                yuv_image = cv2.merge((y, u, v))
                # Convert the YUV image back to the BGR color space
                bright_image = cv2.cvtColor(yuv_image, cv2.COLOR_YUV2BGR)
                image = bright_image
            elif(dat.horison_detect.get()):
                font = cv2.FONT_HERSHEY_SIMPLEX
                canny1 = 5
                canny2 = canny1/4

                blur1 = 13

                bilat_blur = 10

                num_down = 2       # number of downsampling steps
                num_bilateral = bilat_blur  # number of bilateral filtering steps

                img_rgb = image

                # downsample image using Gaussian pyramid
                img_color = img_rgb
                for _ in range(num_down):
                    img_color = cv2.pyrDown(img_color)

                # repeatedly apply small bilateral filter instead of
                # applying one large filter
                for _ in range(num_bilateral):
                    img_color = cv2.bilateralFilter(img_color, d=9,
                                                    sigmaColor=9,
                                                    sigmaSpace=7)

                # upsample image to original size
                for _ in range(num_down):
                    img_color = cv2.pyrUp(img_color)

                #------------Contrast-----------#
                lab= cv2.cvtColor(img_color, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(1,1))
                cl = clahe.apply(l)
                limg = cv2.merge((cl,a,b))
                final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

                #Crop the image to exclude the time stamp
                crop = final[0:525, 100:1280]

                #Crop image (excluding timestamp) to see if horison is present
                crop2 = image[100:455, 100:1180]
                int_range = int(crop2.max())-int(crop2.min())

                #Only continue if the range of pixel intensities are above a threshold
                if int_range > 0:
                    img_use = crop.copy()
                    gray = cv2.cvtColor(img_use,cv2.COLOR_BGR2GRAY)
                    img_use = gray
                    kernel1 = np.ones((1,1), np.uint8)
                    er = cv2.erode(gray, kernel1, iterations = 20)
                    blur = cv2.GaussianBlur(er,(blur1,blur1),0)
                    edges = cv2.Canny(blur,canny1,canny2)
                    edges = cv2.dilate(edges,np.ones((2,2), np.uint8),iterations = 2)
                    edges = cv2.erode(edges,np.ones((2,2), np.uint8),iterations = 2)

                    di = cv2.dilate(edges,np.ones((3,3), np.uint8),iterations = 2)

                    edges2 = cv2.Canny(di,6,1,L2gradient = True)
                    cnts, _= cv2.findContours(edges2.copy(), cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    c_wdt = 0
                    c_hold = None
                    box_hold = None
                    for c in cnts:
                        dR = 0
                        #compute the bounding box for the contour, draw and update text
                        (x,y,w,h) = cv2.boundingRect(c)
                        rect = cv2.minAreaRect(c)
                        box = cv2.boxPoints(rect)
                        box = np.intp(box)
                        dA =  math.sqrt( (box[0][0]- box[1][0] )**2 + ( box[0][1]-box[1][1] )**2 )
                        dB =  math.sqrt( (box[1][0]- box[2][0] )**2 + ( box[1][1]-box[2][1] )**2 )
                        if dA == 0 or dB == 0:
                            continue
                        if dA < dB:
                            dR = dA/dB
                        else:
                            dR = dB/dA
                        if dR <= 0.05:
                            if w > c_wdt:
                                c_wdt = w
                                c_hold = c.copy()
                                box_hold = box.copy()

                    if c_hold is None:
                        angle_contour = "NA"
                        cv2.putText(crop, str(time) + ": " + str(angle_contour),(10,50), font, 1,(0,0,255),2,cv2.LINE_AA)
                    else:
                        cv2.drawContours(crop,c_hold,-1,(125,125,0),2)
                        cv2.drawContours(crop,[box_hold],0,(0,0,255),2)
                        rows,cols = img_use.shape[:2]
                        [vx,vy,x,y] = cv2.fitLine(c_hold, cv2.DIST_L2,0,0.01,0.01)
                        lefty = int((-x*vy/vx) + y)
                        righty = int(((cols-x)*vy/vx)+y)
                        cv2.line(crop,(cols-1,righty),(0,lefty),(125,125,0),2)
                        angle_contour = round(np.arctan2(righty-lefty,(cols-1)-0)*180/np.pi,0)
                        cv2.putText(crop,str(time) + ": " +  str(angle_contour),(10,50), font, 1,(0,0,255),2,cv2.LINE_AA)
                    image = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    dat.df.loc[row_at_time(dat, dat.frame_date),"horison_angle"] = angle_contour
                else:
                    #Blank image - show it unchanged
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            #Show the YOLO results if it is loaded
            if(dat.yolo_loaded ==1):
                #Predict on the frame using the loaded model
                yolo_predict = dat.yolo_model.predict(yolo_image,
                conf = 0.3,
                iou = 0.6,
                nms = True,
                max_det = 50,
                seed = 42,
                verbose=False)
                #Read the results
                model_result = yolo_predict[0]

                #Classifier
                if model_result.probs is not None:
                    #Extract the results and label
                    cls =  round(model_result.probs.top1,2)
                    if cls == 0:
                        cls = 1
                        cls_name = "Krill"
                        font_color = (255, 12, 12) #Red color text
                    else:
                        cls=0
                        cls_name = "No_Krill"
                        font_color = (36, 255, 12) #Green color text
                    #probability values
                    confs =  round(model_result.probs.top1conf.item(),2)
                    #Text to be printed on image
                    text = f'Class: {cls_name}, Conf: {confs}'
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.9
                    font_thickness = 2

                    # Get text size
                    text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]

                    # Calculate the starting point for the text (bottom-right corner)
                    image_height, image_width = image.shape[:2]
                    text_position = (image_width - text_size[0] - 10, image_height - 10)

                    # Draw the text on the image
                    cv2.putText(image, text, text_position, font, font_scale, font_color, font_thickness)

                #Object detector
                elif model_result.boxes is not None:
                    #Find all the bounding boxes
                    bboxes = model_result.boxes.xyxy.int().tolist()
                    #Extract the model results
                    cls =  model_result.boxes.cls.int().tolist()
                    #Extract the probabilities
                    confs =  model_result.boxes.conf.tolist()
                    #Mergee the boxes, labels and probs
                    bb_cls_cf = [(bb,cl,cf) for cl,bb,cf in zip(cls,bboxes,confs)]
                    #Draw the boxes on the image
                    for  bb,cl,cf in bb_cls_cf:
                        b_x1,b_y1,b_x2,b_y2 =  bb
                        cv2.rectangle(image,(b_x1,b_y1),(b_x2,b_y2), (0, 255, 0), 2)
                        cv2.putText(image, str(cf), (b_x1, b_y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
                else:
                    pass

            image = cv2.resize(image,(dat.video_frame.winfo_width(),int(dat.video_frame.winfo_width()/1.5)))
            image = Image.fromarray(image)
            image = ImageTk.PhotoImage(image)

            #wait to make sure the selected playback speed is adhered # TODO:

            while(((datetime.utcnow()-tnow).total_seconds()*1000 < (1000/dat.playback_speed)) and ((datetime.utcnow()-tnow).total_seconds()*1000 < (1000))):
                pass

            dat.panel.configure(image = image)
            dat.panel.image = image
            show_frame_number(dat)
            dat.follow_frame(dat.frame_date)

