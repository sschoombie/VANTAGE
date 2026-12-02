#TO-DO 2024-2-10
# - Add a function to choose the label name
# - Export all columns if more than one label column is specified - currently only 'current_label_col' will be exported.
#add menu entry to load a folder and automatically load all the data.
#Modify so that only video can be loaded and exported as a df
#2025-10-09 Add a function to load MOV files without transforming
#Add function to load CATS tag data without formatting
#Fix sqaushed image with long videos (> 1 hr)

try:
    import cPickle as pickle
except ModuleNotFoundError:
    import pickle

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
from datetime import datetime,timedelta
import time

import sys
import numpy as np
import os
import glob
import math

from pytz import utc

import subprocess
import json

from Data_Frame import Data_Frame, temp_Data_Frame

#This is only for YOLO models
try:
    from ultralytics import YOLO
except (ImportError, OSError) as e: #OSError: torch could not load its DLLs (e.g. missing Visual C++ Redistributable)
    print("ultralytics/torch could not be loaded - YOLO models won't be available:", e)

#############################################
# Shared helpers                            #
#############################################
#Video file types that VANTAGE works with (any letter case)
VIDEO_EXTS = (".mp4", ".mov")

def list_videos(wd):
    #Sorted list of the video files in a folder
    return sorted(f for f in os.listdir(wd) if f.lower().endswith(VIDEO_EXTS))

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
    #Row number of a video in the video-times table (vt.csv), matched on the name without extension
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
    return ts.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

def creation_time_shift(dat):
    #Difference between a video's creation time (from the file metadata) and its start on the data clock:
    #the video offset, plus the clip length when the creation time is the FIRST frame (menu option)
    shift = pd.Timedelta(dat.video_offset)
    if dat.vid_creation_time.get() == 1:
        shift = shift + pd.Timedelta(seconds = dat.frame_count / dat.fps)
    return shift

def ask_video_start(self, dat, video_name, problem, reason, expected_start):
    #Ask how to fix a video start time that does not fit with the neighbouring video:
    #use the expected (auto) time, type the video creation time (pre-filled with the expected
    #creation time), or keep the metadata time.
    #Everything shown and typed is the video CREATION time (as in the file metadata); it is
    #converted to the data clock with the current video offset.
    #Returns the chosen start time on the data clock, or None to keep the metadata time.
    shift = creation_time_shift(dat)
    metadata_creation = dat.vid_start_date - shift
    expected_creation = expected_start - shift
    gap = (metadata_creation - expected_creation).total_seconds()
    w = tk.Toplevel(self)
    w.title("Video timestamp check")
    w.attributes('-topmost',True)
    w.resizable(False, False)
    result = []

    tk.Label(w, justify = "left", padx = 10, pady = 10, text =
             f"The timestamp of {video_name} {problem}.\n\n"
             f"Video creation time (metadata):   {format_time(metadata_creation)} UTC\n"
             f"Expected creation time:               {format_time(expected_creation)} UTC\n"
             f"Difference:                                    {gap:+.2f} s\n\n"
             f"Expected = {reason}.").pack(anchor = "w")

    def use_auto():
        result.append(expected_start)
        w.destroy()
    tk.Button(w, text = "Use auto timestamp (" + format_time(expected_creation) + ")", command = use_auto).pack(fill = "x", padx = 10, pady = 4)

    #Manual entry of the video creation time - starts at the best known (expected) creation time
    manual = tk.Frame(w)
    manual.pack(fill = "x", padx = 10, pady = 4)
    tk.Label(manual, text = "Video creation time (UTC):").pack(side = "left")
    entry = tk.Entry(manual, width = 26)
    entry.insert(0, format_time(expected_creation))
    entry.pack(side = "left", padx = 5)
    def use_manual():
        text = entry.get().strip()
        try:
            chosen = pd.to_datetime(text, utc = True)
        except (ValueError, TypeError):
            chosen = pd.NaT
        if pd.isna(chosen):
            messagebox.showwarning("Video timestamp check", f"'{text}' is not a valid time.\nUse the format YYYY-MM-DD HH:MM:SS.fff", parent = w)
            return
        result.append(chosen + shift) #creation time -> data clock
        w.destroy()
    tk.Button(manual, text = "Use time entered", command = use_manual).pack(side = "left")
    entry.bind("<Return>", lambda event: use_manual())

    #Keep the metadata time (closing the window does the same)
    tk.Button(w, text = "Keep metadata time", command = w.destroy).pack(fill = "x", padx = 10, pady = (4, 10))

    w.grab_set() #Answer this window before using the main window
    entry.focus_set()
    self.wait_window(w)
    return result[0] if result else None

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

def read_video_last_date(dat, path = None, frame_count = None, fps = None):
    #Read the video timestamp (POSIX seconds) from the file metadata with ffprobe.
    #Falls back to the file's modified time (the end of the clip) if there is no creation time.
    #By default this is for the loaded video (dat.vid1); pass path/frame_count/fps for another video.
    path = dat.vid1 if path is None else path
    frame_count = dat.frame_count if frame_count is None else frame_count
    fps = dat.fps if fps is None else fps
    ffprobe_command = ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_format', path]
    try:
        metadata = json.loads(subprocess.check_output(ffprobe_command, stderr=subprocess.STDOUT).decode('utf-8'))
        creation_time = metadata.get('format', {}).get('tags', {}).get('creation_time')
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError) as e:
        print("ffprobe error:", e)
        creation_time = None

    if creation_time is None:
        print('no creation time')
        return os.path.getmtime(path)

    print("last date (i.e. creation time): " + str(pd.to_datetime(creation_time,utc = utc)))
    last_date = pd.to_datetime(creation_time,utc = utc).timestamp()
    if dat.vid_creation_time.get() == 1:
        #Creation time is the FIRST frame - move it to the end of the clip
        last_date = last_date + frame_count / fps
    return last_date

def vt_is_set(dat, row):
    #True if the video in this row of vt.csv has been synced
    is_set = dat.vt.loc[row, "set"]
    return pd.notna(is_set) and int(is_set) == 1

def nearest_synced_offset(dat, row):
    #Video offset of the nearest synced video in vt.csv: the closest one before this row
    #(as when stepping through the videos with Next), otherwise the closest one after it.
    #Returns (offset, video name), or (current offset, None) if no video has been synced.
    order = list(range(row - 1, -1, -1)) + list(range(row + 1, len(dat.vt)))
    for r in order:
        if vt_is_set(dat, r):
            return dat.vt.loc[r, "vid_start_date"] - dat.vt.loc[r, "Timestamp"], dat.vt.loc[r, "vid"]
    return pd.Timedelta(dat.video_offset), None

def video_clocks(dat):
    #Start time (data clock) and frame rate of every video in the video directory, without loading them.
    # - Synced videos use vt.csv
    # - Other videos use their metadata time plus the offset of the nearest synced video, unless that
    #   does not follow on from the previous video (more than vid_gap_tolerance seconds off): successive
    #   clips follow each other with no gap, so the end of the previous video is used instead
    #   (the 'auto timestamp' of the Next video check)
    #Returns {video: (start, fps, how)} where how is None for synced videos, otherwise a description.
    #Videos that cannot be read are left out.
    tolerance = getattr(dat, "vid_gap_tolerance", 2.0) #seconds
    clocks = {}
    prev_end = None
    prev_name = None
    for video_name in list_videos(dat.wd):
        path = dat.wd + "/" + video_name
        cap = cv2.VideoCapture(path)
        fps = int(round(cap.get(cv2.CAP_PROP_FPS)))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if fps <= 0:
            print(f"Could not read {video_name}")
            prev_end = None
            continue
        row = vt_row(dat, video_name)
        if vt_is_set(dat, row):
            start, how = dat.vt.loc[row, "vid_start_date"], None
        else:
            offset, source = nearest_synced_offset(dat, row)
            last_date = read_video_last_date(dat, path, frame_count, fps)
            start = pd.to_datetime(last_date, unit = 's', utc = utc) + offset
            how = f"metadata + offset of {source or 'current video'}"
            if prev_end is not None and abs((start - prev_end).total_seconds()) > tolerance:
                start = prev_end
                how = f"auto - end of {prev_name} (metadata did not fit)"
        clocks[video_name] = (start, fps, how)
        prev_end = start + pd.Timedelta(seconds = frame_count / fps)
        prev_name = video_name
    return clocks

def frame_seconds(dat, frame, fps):
    #Time of a frame from the start of the video, in seconds (same rule as plot_frame,
    #including the clock correction for Little Leonardo cameras)
    seconds = float(frame)/fps
    if dat.cam_type.get() == "LL":
        seconds = seconds - (0.05359 + 0.0000145 * frame)
    return seconds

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
    #Set dat.vid_start_date (and dat.video_offset) for a video:
    #from vt.csv if the video has been synced, otherwise from the metadata time plus the current offset
    row = vt_row(dat, video_name)
    is_set = dat.vt.loc[row, "set"]
    if pd.notna(is_set) and int(is_set) == 1:
        dat.vid_date_set = 1
        dat.vid_start_date = dat.vt.loc[row, "vid_start_date"]
        print(f"Video start date: {dat.vid_start_date}")
        dat.video_offset = dat.vid_start_date - dat.vt.loc[row, "Timestamp"]
        print("offset: " + str(dat.video_offset))
    else:
        dat.vid_date_set = 0
        dat.vid_start_date = pd.to_datetime(dat.vid_last_date ,unit = 's',utc = utc)
        print("original date: " + str(dat.vid_start_date))
        dat.vid_start_date = dat.vid_start_date + dat.video_offset
        print("offset: " + str(dat.video_offset))
        print("adjusted date: " + str(dat.vid_start_date))

def run_ffmpeg(self, ffmpeg_command, title, fcount, n_files):
    #Run an ffmpeg command while showing a progress window with a Cancel button.
    #Returns True if ffmpeg succeeded, False if it failed, and None if it was cancelled.
    cancelled = []
    wvc = tk.Toplevel(self)
    wvc.title(title)
    wvc.geometry("400x200")
    wvc.protocol("WM_DELETE_WINDOW", lambda: cancelled.append(True))
    tk.Label(wvc, text="Please wait - this may take a while").pack()
    tk.Label(wvc, text=f"Busy with file {fcount}/{n_files} ").pack()
    tk.Button(wvc,text = "Cancel",command = lambda: cancelled.append(True)).pack()
    pbvc = ttk.Progressbar(wvc, orient='horizontal', mode='determinate', length=100)
    pbvc.pack()

    try:
        bg_process = subprocess.Popen(ffmpeg_command)
    except FileNotFoundError:
        wvc.destroy()
        showinfo(title='ffmpeg not found', message='ffmpeg is not installed or not on the PATH')
        return None

    #Keep moving the progressbar up and down until the process is done
    i_wait = 0
    b_up = True
    while bg_process.poll() is None:
        if cancelled:
            bg_process.terminate()
            bg_process.wait()
            break
        self.update()
        pbvc['value'] = i_wait * 10
        if b_up:
            i_wait += 1
            if i_wait > 10:
                b_up = False
        else:
            i_wait -= 1
            if i_wait < 0:
                b_up = True
        time.sleep(0.05)

    wvc.destroy()
    if cancelled:
        print("Cancelled - the last output file may be incomplete")
        return None
    if bg_process.returncode != 0:
        print(f"ffmpeg failed (exit code {bg_process.returncode})")
        return False
    return True

def link_columns_as_object(dat):
    #The video link columns hold text ("NA", "", file names), numbers (frames) and times (vid_time).
    #pandas 3 does not allow mixing these in a text or number column, so keep them as general 'object' columns
    for col in ("vid", "frame", "vid_time"):
        if col in dat.df.columns and dat.df[col].dtype != object:
            dat.df[col] = dat.df[col].astype(object)

def apply_sync(dat):
    #Synchronise the current video with the data: the current video frame (dat.frame_date)
    #is matched to the selected data point (dat.IMU_date). The result is saved to vt.csv
    #and the video name, frame and video time are written to the data rows covered by the video.
    dat.date_set = 1
    try:
        dat.btn_SYNC.configure(bg = 'green')
    except (AttributeError, tk.TclError):
        pass
    dat.bexported = False #Reset the PCE export flag
    print('synch video and IMU')

    video_name = dat.video_name
    print("video name: " + video_name)
    #First we find any data that might have been saved for this video and remove it
    #This step is very important if adjustments are made to the time synch
    link_columns_as_object(dat)
    v_rows = dat.df[dat.df['vid'] == video_name].index
    dat.df.loc[v_rows,["BEHAV"]] = 0
    dat.df.loc[v_rows,["vid","frame","vid_time"]] = ""

    dur = dat.frame_count/dat.fps
    print(f"Duration: {dur}")

    idx_start1 = row_at_time(dat, dat.vid_start_date)
    idx_end1 = row_at_time(dat, dat.vid_start_date + timedelta(seconds = dur))

    #Save any previous annotations, then clear the rows covered by the video
    label_col = dat.df.columns.get_loc(dat.current_label_col)
    pce_hold = dat.df.iloc[idx_start1:idx_end1, label_col].copy()
    dat.df.iloc[idx_start1:idx_end1, label_col] = 0
    for col in ("vid", "frame", "vid_time"):
        dat.df.iloc[idx_start1:idx_end1, dat.df.columns.get_loc(col)] = ""

    offset_hold = dat.video_offset
    print("holding offset: " + str(offset_hold))
    new_offset = dat.IMU_date - dat.frame_date
    print("new offset: " + str(new_offset))
    print(f"Video start date: {dat.vid_start_date}")
    dat.vid_start_date = dat.vid_start_date + new_offset
    dat.video_offset = offset_hold + new_offset
    print(f"Corrected start date: {dat.vid_start_date}")

    #Save the result to the video-times table
    row = vt_row(dat, video_name)
    dat.vt.loc[row, "vid_start_date"] = dat.vid_start_date
    dat.vt.loc[row, "Timestamp"] = dat.vid_start_date - dat.video_offset
    dat.vt.loc[row, "video_offset"] = dat.video_offset.total_seconds()
    dat.vt.loc[row, "set"] = 1
    dat.vid_date_set = 1
    if dat.view_only == False:
        dat.vt.to_csv(dat.wd + "/vt.csv",index = False)
    else:
        print("View only mode - vt not saved")

    #Write the video name, frame number and video time to the rows covered by the video
    idx_start2 = row_at_time(dat, dat.vid_start_date)
    idx_end2 = row_at_time(dat, dat.vid_start_date + timedelta(seconds = dur))
    dat.df.iloc[idx_start2:idx_end2, dat.df.columns.get_loc("vid")] = video_name
    dat.df.iloc[idx_start2:idx_end2, dat.df.columns.get_loc("frame")] = np.linspace(0,dat.frame_count,idx_end2 - idx_start2)
    dat.df.iloc[idx_start2:idx_end2, dat.df.columns.get_loc("vid_time")] = dat.df.iloc[idx_start2:idx_end2,dat.time_col].dt.floor('s') - dat.video_offset

    #Put the saved annotations back at the new position (as far as the data goes)
    n_hold = min(len(pce_hold), len(dat.df) - idx_start2)
    dat.df.iloc[idx_start2:idx_start2 + n_hold, label_col] = pce_hold.values[:n_hold]

class Menu_functions_FILE(Data_Frame):

    def load_csv(self,dat):
############
# load_csv #
############
# This function reads a selected csv file into low_memory
# The file is the raw data - this file will not be modified, rather additonal files are created to store analysed data.
        #Check to see if view_only mode is selected
        if dat.view_only:
            filename = dat.filename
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
        date_diffs = dat.df[dat.time_col_string].diff()
        dat.frequency = int(round(1/(date_diffs).mean().total_seconds(),0))
        print("Sampling rate is: " + str(dat.frequency))

        #############################
        #Load data already processed
        #############################
        ###############
        # 1- OUT file #
        ###############
        pre,ext = os.path.splitext(dat.filename)
        out_file = pre + "_OUT.csv"
        standard_cols = ["vid", "frame", "vid_time", "cfilter", "BEHAV"]

        if os.path.exists(out_file):
            temp_df = pd.read_csv(out_file,low_memory=False)

            #Label columns are all the saved columns except the standard video columns
            dat.all_label_col = [col for col in temp_df.columns if col not in standard_cols]

            #Copy the saved columns into the data
            #(saved annotations replace any column with the same name in the raw file)
            for col in temp_df.columns:
                dat.df[col] = temp_df[col]

            dat.out_file_loaded = True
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
        if dat.bexported == False and dat.view_only == False:
            #Yes - save and exit; No - exit without saving; Cancel - stay
            res = tk.messagebox.askyesnocancel("Close without saving","New ANNOTATIONS aren't saved. Save them now?")
            if res is None:
                return
            if res:
                Menu_functions_EXPORT.export_events(self,dat)
        elif not tk.messagebox.askyesno("Exit","Are you sure?"):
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
    def creation_time(self,dat):
        #Check which option is chosen from the menu and print the approriate warning
        if dat.vid_creation_time.get():
            showinfo(title='Creation time',message='Creation time is the FIRST frame of the video')
        else:
            showinfo(title='Creation time',message='Creation time is the LAST frame of the video')

    def load_avi(self,dat,filename = "",expected_start = None,expected_end = None):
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
            file_types = (('Video files', '*.mp4 *.MP4 *.mov *.MOV'),('All files', '*.*'))
            filename = fd.askopenfilename(
                        title='Open a file',
                        initialdir=dat.wd,
                        filetypes=file_types)
        if not filename:
            return

        #The video has to be listed in vt.csv (i.e. be in the video directory)
        video_name = os.path.basename(filename)
        if vt_row(dat, video_name) is None:
            showinfo(title='Video not found', message=f"{video_name} is not in the video directory list (vt.csv). Choose a video from the video directory, or set the directory again.")
            return

        dat.vid1 = filename
        dat.video_name = video_name
        dat.vid = cv2.VideoCapture(dat.vid1)
        dat.fps = int(round(dat.vid.get(cv2.CAP_PROP_FPS)))
        dat.frame_count = int(dat.vid.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Frame count: {dat.frame_count}")
        print(f"FPS: {dat.fps}")
        if dat.fps <= 0:
            showinfo(title='Video error', message=f"Could not read {video_name}")
            return

        #Get the timestamp time from the video metadata
        dat.vid_last_date = read_video_last_date(dat)

        videos = list_videos(dat.wd)
        dat.v_num = videos.index(video_name) if video_name in videos else 0
        pre,ext = os.path.splitext(filename)
        dat.frame = 0
        print(video_name)

        resolve_video_start(dat, video_name)

        #Sanity check (only for videos that have not been manually synced):
        #successive clips are assumed to follow each other with no gap,
        #so this clip should start where the previous clip ended (Next video),
        #or end where the following clip started (Previous video)
        if dat.vid_date_set == 0:
            if expected_start is not None:
                neighbour_msg = "does not follow on from the previous video"
                reason_msg = "end of previous video"
            elif expected_end is not None:
                expected_start = expected_end - pd.Timedelta(seconds = dat.frame_count / dat.fps)
                neighbour_msg = "does not run up to the start of the following video"
                reason_msg = "start of following video minus this video's duration"
            if expected_start is not None:
                tolerance = getattr(dat, "vid_gap_tolerance", 2.0) #seconds
                gap = (dat.vid_start_date - expected_start).total_seconds()
                print(f"Expected start: {expected_start} (gap {gap:+.2f} s)")
                if abs(gap) > tolerance:
                    #Ask: auto (expected) time, a typed time, or keep the metadata time
                    chosen = ask_video_start(self, dat, video_name, neighbour_msg, reason_msg, expected_start)
                    if chosen is not None:
                        dat.vid_start_date = chosen
                        #Keep the stored metadata time consistent with the corrected start
                        dat.vid_last_date = (chosen - pd.Timedelta(dat.video_offset)).timestamp()
                        print("start date overridden: " + str(dat.vid_start_date))
                    else:
                        print("metadata start date kept")

        dat.frame_date=dat.vid_start_date

        dat.frame = 1
        dat.vid.set(1,dat.frame)
        s, dat.image = dat.vid.read()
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
            dat.frame = int(ival)
            dat.vid.set(1,int(ival))
            Keyboard_functions.plot_frame(self,dat)

        dat.tbar = tk.Scale(from_=0, to=dat.vid.get(cv2.CAP_PROP_FRAME_COUNT)-1, orient=tk.HORIZONTAL, command=on_trackbar, showvalue= 1,length = dat.video_frame.winfo_width())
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

        if(dat.date_set == 1 and dat.df_loaded == True):
            dat.ax_main.cla()

            last_row = len(dat.df) - 1
            dat.vid_idx_start = row_at_time(dat, dat.vid_start_date)
            dat.vid_idx_end = min(dat.vid_idx_start + int((dat.frame_count/dat.fps)*dat.frequency), last_row)
            dat.sub_min = dat.vid_idx_start
            print(dat.sub_min)

            #Add the brightness of the squashed image to the data (column 'val')
            if has_squash:
                try:
                    #We only use the red channel and blur it to reduce noise
                    r, g, b = cv2.split(dat.sq_img)
                    blur = cv2.GaussianBlur(r,(11,11),0)
                    fps = dat.fps
                    #Choose a window to smooth the data over (seconds)
                    window = 10
                    #Rolling mean of the red channel values over the chosen window
                    image_mean = pd.DataFrame(blur[-1,:]).rolling(fps*window).mean()

                    #Create a dataframe of the values and assign frame numbers
                    ts_diff = pd.DataFrame(image_mean.values,columns = ["val"]) #Smoothed values of the red channel
                    ts_diff['frame'] = range(len(ts_diff))
                    ts_diff['sq_seconds'] = pd.to_timedelta(ts_diff.frame/fps, unit = 's')
                    ts_diff[dat.time_col_string] = dat.vid_start_date + ts_diff['sq_seconds']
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
        #Add button to synchronize time
        Menu_functions_FILE.add_synch_button(self,dat)

    def load_audio(self,dat):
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

    def save_wd(self):
        #Check to see if view_only mode is selected
        if self.view_only:
            foldername = self.wd
        else:
            foldername = fd.askdirectory()
        if not foldername:
            print("No folder chosen")
            return
        self.wd = foldername
        disable_button(self, 'btn_4')
        self.bwd_set = True
        print("Directory changed: " + self.wd)

        files_avi = list_videos(self.wd)
        vt_file = foldername + "/vt.csv"

        if os.path.exists(vt_file):
            print("vt file already present")
            print('reading: ' + vt_file)
            self.vt = pd.read_csv(vt_file)
            self.vt["vid_start_date"] = pd.to_datetime(self.vt["vid_start_date"],format = "mixed",utc =utc)
            self.vt["Timestamp"] = pd.to_datetime(self.vt["Timestamp"],format = "mixed",utc =utc)
            self.vt_present = True
            if (self.vt["set"] == 1).any():
                print("date already set")
                self.date_set = 1

            #Update the vt file with any new video files
            new_rows = [{'vid': nf, 'set': 0} for nf in files_avi if nf not in self.vt['vid'].values]
            if new_rows:
                new_df = pd.DataFrame(new_rows)
                #Add NA values
                for col in self.vt:
                    if col not in new_df.columns:
                        new_df[col] = np.nan
                self.vt = pd.concat([self.vt, new_df], ignore_index=True)
                print(f"Added {len(new_rows)} new file(s)")
                self.vt = self.vt.sort_values(by='vid').reset_index(drop=True)
                self.vt.to_csv(vt_file,index = False)
                print("vt file UPDATED")

            # find rows in vt that are not present in the folder anymore
            removed_files = self.vt[~self.vt['vid'].isin(files_avi)]
            if not removed_files.empty:
                self.vt = self.vt[self.vt['vid'].isin(files_avi)].reset_index(drop=True)
                print(f"Removed {len(removed_files)} missing file(s):")
                print(removed_files['vid'].tolist())
                self.vt = self.vt.sort_values(by='vid').reset_index(drop=True)
                self.vt.to_csv(vt_file,index = False)
                print("vt file UPDATED")
        else:
            vt = pd.DataFrame(columns = ("vid","vid_start_date","Timestamp","video_offset","set"))
            vt["vid"] = files_avi
            vt["vid_start_date"] = "NA"
            vt["Timestamp"] = "NA"
            vt["video_offset"] = "NA"
            vt["set"] = 0
            vt.to_csv(vt_file,index = False)
            print("vt file created")
            self.vt = vt
            self.vt_present = True

    #2025-10-10 - Added this for videos from CATS tags with broken indexing in the MOV file
    def fix_video_index(self,dat):
        #Choose files to fix
        video_file_types = (('MOV files', '*.mov *.MOV'),('All files', '*.*'))
        filename = fd.askopenfilename(
                    title='Select video file(s)',
                    multiple = True,
                    filetypes = video_file_types
                    )
        if not filename:
            return

        #Make sure you want to continue with all the files
        res = tk.messagebox.askyesno("Video convert",f"{len(filename)} files selected. Continue?")
        if res:
            for fcount, input_video in enumerate(filename, start = 1):
                #Load the input file and read the creation date
                #Preserving the creation date is important for time keeping
                vid = cv2.VideoCapture(input_video)
                fps = int(round(vid.get(cv2.CAP_PROP_FPS)))
                frame_count = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
                if fps <= 0:
                    print(f"Could not read {input_video} - skipped")
                    continue
                #Get the last modified date (i.e. the saved time)
                vid_last_date = os.path.getmtime(input_video) #Read file creation date (this is the date at the end of the clip) and covert to POSIX
                #Convert to a datetime object and subtract the total video duration (in seconds) - this gives the creation time
                creation_time = datetime.fromtimestamp(vid_last_date -(frame_count/fps))
                #Output file name
                name, ext = os.path.splitext(input_video)
                indexed_file = f"{name}_indexed{ext}"

                #Next we use ffmpeg to fix the indexing
                ffmpeg_command = [
                    "ffmpeg", "-y",
                    "-i", input_video,
                    "-c", "copy",
                    "-map", "0",
                    "-movflags", "+faststart",
                    "-metadata", f"creation_time={creation_time}",
                    indexed_file
                ]

                result = run_ffmpeg(self, ffmpeg_command, "Fixing broken indexing", fcount, len(filename))
                if result is None:
                    break
                print("Indexing successful." if result else "Indexing failed: " + input_video)
    #END fix_video_index

    def convert_video(self,dat):
        #Choose files to convert to MP4
        video_file_types = (('AVI files', '*.avi *.AVI'),('All files', '*.*'))
        filename = fd.askopenfilename(
                    title='Select video file(s)',
                    multiple = True,
                    filetypes = video_file_types
                    )
        if not filename:
            return

        #Make sure you want to continue with all the files
        res = tk.messagebox.askyesno("Video convert",f"{len(filename)} files selected. Continue?")
        if res:
            for fcount, input_video in enumerate(filename, start = 1):
                #Load the input file and read the creation date
                #Preserving the creation date is important for time keeping
                vid = cv2.VideoCapture(input_video)
                fps = int(round(vid.get(cv2.CAP_PROP_FPS)))
                frame_count = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
                if fps <= 0:
                    print(f"Could not read {input_video} - skipped")
                    continue
                #Get the last modified date (i.e. the saved time)
                vid_last_date = os.path.getmtime(input_video) #Read file creation date (this is the date at the end of the clip) and covert to POSIX
                #Convert to a datetime object and subtract the total video duration (in seconds) - this gives the creation time
                creation_time = datetime.fromtimestamp(vid_last_date -(frame_count/fps))
                #Output file name
                output_video = os.path.splitext(input_video)[0] + ".mp4"
                #Next we build the ffmpeg command
                #The creation time is kept by specifying it in 'metadata'
                # -y makes sure we overwrite any previous videos with the same name
                #We re-encode to h.264 format with a constant frame rate
                frame_rate = 25

                ffmpeg_command = [
                    'ffmpeg',
                    '-i', input_video,
                    '-vf', f'fps={frame_rate}',
                    '-c:v', 'libx264',
                    '-crf', '25',
                    '-preset','medium',
                    '-f','mp4',
                    '-metadata', f'creation_time={creation_time}',
                    output_video,
                    "-y"
                ]

                result = run_ffmpeg(self, ffmpeg_command, "MP4 Conversion", fcount, len(filename))
                if result is None:
                    break
                print("Conversion successful." if result else "Conversion failed: " + input_video)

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

        dat.vline3 = dat.ax_zoom.axvline(x = dat.df.iloc[dat.sub_min,dat.time_col],color = 'green')

        #Attach a function to the button press event in the main plot
        dat.figure_canvas_zoom.mpl_connect("scroll_event", dat.zoom_scroll)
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

        t_df = dat.df.iloc[np.arange(dat.dive_min,dat.dive_max,1),:]
        plt.specgram(t_df["accX"], Fs = dat.frequency)
        plt.title('matplotlib.pyplot.specgram() Example\n',
                  fontsize = 14, fontweight ='bold')
        plt.show()
    def notch_filter(dat):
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

class Menu_functions_ANALYSIS(Data_Frame):
    def acc_metrics(self,dat):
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
            date_diffs = dat.df[dat.time_col_string].diff()
            sampling_rate = int(round(1/(date_diffs).mean().total_seconds(),0))
            print("Sampling rate is: " + str(sampling_rate))
            rolling_window1 = sampling_rate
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

            wtemp.destroy()

        #Create the button and add the
        btnApply = tk.Button(wtemp,text = "Apply",command = tapply)
        btnApply.grid(row = 3, column = 0)

    def find_dives(self,dat):
        #First specify the column with depth
        s_col = ask_column(self, "Please select the column with depth (in m)", dat.df.columns.tolist(), initial = 'Select depth column')
        if s_col is None:
            return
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
        print("Squash vid")
        if dat.wd is None:
            showinfo(title='No video directory',message="Set the video directory first")
            return
        dat.bsquash = True
        for video_file in list_videos(dat.wd):
            if dat.bsquash == False:
                break
            filename = dat.wd +'/' + video_file
            #Skip videos that have already been squashed (they have a "_squash.jpg" file)
            squash_file = os.path.splitext(filename)[0] + "_squash.jpg"
            if os.path.exists(squash_file):
                continue

            #Load the video
            cap = cv2.VideoCapture(filename)
            #Get the number of frames - this will be the width of the output image
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            frame_num = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if frame_count <= 0 or fps <= 0:
                print(f"Could not read {video_file} - skipped")
                continue

            v_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            v_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            #Vertical image
            #Keep cols (width) and replace rows (height) with video frames
            img = np.zeros((frame_count+1, v_width, 3), np.uint8)

            #Choose the reference row
            ref_row = int(v_height*0.3)

            #Create a new window to show a progress bar and cancel button
            w2 = tk.Toplevel(self)
            w2.title("Squashing image")
            w2.geometry("400x200")
            tk.Label(w2, text="Please wait - this may take a while").pack()
            tk.Label(w2, text=video_file).pack()
            def fcancel():
                dat.bsquash = False
            w2.protocol("WM_DELETE_WINDOW", fcancel)
            #Place a cancel button
            tk.Button(w2,text = "Cancel",command = fcancel).pack()

            #Initiate the progress bar
            pb = ttk.Progressbar(w2, orient='horizontal', mode='determinate', length=350)
            pb.pack()
            #Loop through all the frames and save the reference row (pixels) to the empty image
            print("Squashing in progress...")
            while True:
                # Read a frame from the video
                ret, frame = cap.read()

                frame_proportion = int(frame_num/frame_count*100)
                if ret:
                    frame_num = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    pb['value'] = frame_proportion
                    self.update()

                    #Extract a single row from the frame
                    frame2 = frame[ref_row,:,:].copy() #vertical image

                    #Get the mean value for each channel
                    frame2[:,0] = frame2[:,0].mean()
                    frame2[:,1] = frame2[:,1].mean()
                    frame2[:,2] = frame2[:,2].mean()

                    img[frame_num,:,:] = frame2  #Vertical image
                else:
                    frame_num = frame_num + 1

                    img[frame_num,:,:] = 0  #Vertical image
                    print(f"Frame {frame_num} missing")

                    cap.set(1,frame_num)

                # If there are no more frames, break out of the loop
                if (frame_num >= frame_count)  or (dat.bsquash == False):
                    print("end of video")
                    break

            if dat.bsquash == False:
                w2.destroy()
                print("Squashing cancelled")
                break

            #Smooth image pixels over 1 second
            print("smoothing image")
            img_smooth = img.copy()
            for row in range(v_width):
                img0 = pd.DataFrame(img[:,row,0]).rolling(fps).max()
                img1 = pd.DataFrame(img[:,row,1]).rolling(fps).max()
                img2 = pd.DataFrame(img[:,row,2]).rolling(fps).max()
                img_smooth[:,row,0] = img0.iloc[:,0]
                img_smooth[:,row,1] = img1.iloc[:,0]
                img_smooth[:,row,2] = img2.iloc[:,0]

            #For vertical image
            img_rot =cv2.rotate(img_smooth, cv2.ROTATE_90_COUNTERCLOCKWISE)
            print("Saving image - please wait")
            cv2.imwrite(squash_file, img_rot)
            w2.destroy()
            print("Squashed image saved")

    def sync_dives_manual(self,dat):
            if not dat.video_loaded or 'dive_dur' not in dat.df.columns:
                showinfo(title='Dive time synchronize',message= "Please load DATA and VIDEO first and identify DIVES")
                return
            w2 = tk.Toplevel(self)
            w2.title("Dive time synchronize")
            w2.geometry("800x1000")
            def fsynch(self,dat):
                #Find the dive times by subtracting the end frame number from the start
                #Divide by FPS to get back to seconds
                d1diff = np.round((dat.d1b - dat.d1a)/dat.fps)
                d2diff = np.round((dat.d2b - dat.d2a)/dat.fps)
                d3diff = np.round((dat.d3b - dat.d3a)/dat.fps)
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
                    showinfo("Dive sync SUCCESFUL","Time synchronized, please check to make sure")
                    #point the IMU to the right point
                    d1time = dive.loc[dive['dive_num'] == udives[d_hold],dat.time_col_string].reset_index()
                    dat.IMU_date = d1time.loc[0,dat.time_col_string]

                    #point the vid to the right point
                    dat.frame = dat.d1a
                    dat.vid.set(1,dat.frame)
                    Keyboard_functions.plot_frame(self,dat)
                    #Synchronise the time
                    apply_sync(dat)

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
        if not dat.video_loaded:
            showinfo(title='Synch ERROR',message="Load a video first")
            return
        if 'dpoint' not in dat.df.columns or 'dive_dur' not in dat.df.columns:
            showinfo(title='Synch ERROR',message="Find dives first (Functions - Find dives)")
            return
        pre,ext = os.path.splitext(dat.vid1)
        squash_file = pre + "_squash.jpg"
        if os.path.exists(squash_file):
            img= cv2.imread(squash_file,1)
            if img.shape[1] < img.shape[0]:
                showinfo(title='Image ERROR',message="ERROR - image shape seems to be incorrect")
                print("ERROR - image shape seems to be incorrect")
            else:
                #Split the colour image into channels (blue, green, red)
                b, g, r = cv2.split(img)
                #We only use the red channel and blur it to reduce noise
                blur = cv2.GaussianBlur(r,(11,11),0)  #blur image to reduce noise
                #Save the frame rate
                fps = dat.fps
                #Choose a window to smooth the data over
                window = 10
                #Specificy the minimum dive duration (i.e. minimum time between dive starts)
                dive_duration = 20

                #Get a rolling mean of the red channel values over the chosen window
                #(every row of the squashed image holds the same values, so one row is enough)
                image_mean = pd.DataFrame(blur[-1,:]).rolling(fps*window).mean()

                #Create a dataframe of the values and assign frame numbers
                ts_diff = pd.DataFrame(image_mean.values,columns = ["val"]) #Smoothed values of the red channel
                #Get the slope of the values
                ts_diff['val_slope'] = ts_diff['val'].diff()
                ts_diff['raw'] = blur[0,:]                                 #Raw values
                ts_diff['frame'] = range(len(ts_diff))                      #Frame number
                ts_diff['dive'] = 0                                         #Dive start indicator (0 or 1)
                ts_diff['seconds'] = pd.to_timedelta(ts_diff.frame/fps, unit = 's')
                #Calculate the timestamp by using the creation date of the file
                ts_diff[dat.time_col_string] = pd.to_datetime(dat.vid_last_date ,unit = 's',utc = utc) + ts_diff['seconds']

                #Normalize the values for later plotting
                ts_diff['val_norm'] = (ts_diff['val'] - np.min(ts_diff['val'])) / (np.max(ts_diff['val']) - np.min(ts_diff['val']))

                #Find values where the smoothed values go below a threshold
                small_th = 50
                small_val = np.where(ts_diff.val < small_th)[0]

                #We also set an upper threshold where values have to cross before a new low value can be chosen
                large_th = 100

                #Assign identifiers to monitor if values are within our chosen margins (see for-loop below)
                prev_dive = 0
                next_high = 0

                #An empty list to keep the row indices where we identify dive starts
                dive_starts = []
                ts_diff['dive'] = 0

                #Loop through all the small values and see if they are elligible to be dive starts
                for i in range(len(small_val)-1):
                    row = small_val[i]
                    #Continue if the value has increased sufficiently
                    if row > next_high:
                        dur = row - prev_dive
                        #We only save the row index if the value changed from high (large_th) to low (small_th) and the duration to the previous valid point is long enough (dive_dur)
                        if (prev_dive == 0) or (dur > fps*dive_duration):
                            #Now we look for the point where the dive starts
                            #We look for a change in slope - i.e. rapid change in light conditions as the bird dives
                            for islope in range(row,prev_dive,-1):
                                if ts_diff.val_slope[islope] > -0.25:
                                    i_start = islope

                                    dive_starts.append(i_start)
                                    prev_dive = row
                                    ts_diff.loc[i_start,"dive"] = 1
                                    break

                            next_high = ts_diff.val[row:len(ts_diff)] > large_th
                            if not next_high.any():
                                break
                            next_high = next_high[next_high == True].index[0]
                #Finally - we get the time difference between the identified dive starts to compare to the TDR data
                vdiff = ts_diff[ts_diff.dive == 1]
                if len(vdiff) < 2:
                    print("could not find match - fewer than two dives found in the video")
                    return
                #Save the time of the seconds dive start (the first dive start will have a diff value of 0 and will be skipped below)
                v_frame = vdiff.reset_index().loc[1,'frame']
                #Now calculate the time difference between the dive starts
                vdiff = vdiff[dat.time_col_string].diff().dt.total_seconds().fillna(0).astype(int)

                print("Video dive times")
                print(vdiff)

                #Get dive start times from TDR data
                dive_df = dat.df[dat.df['dpoint'] == 1 ].reset_index()
                dive_df = dive_df[dive_df['dive_dur'] > 20].reset_index()

                tdrdiff = dive_df[dat.time_col_string].diff().dt.total_seconds().fillna(0).astype(int)

                min_diff = 9999
                i_min = 0
                for i in range(len(tdrdiff) - (len(vdiff)-1)):
                    i_diff = (np.mean(abs(tdrdiff[i:i+(len(vdiff)-1)].values - vdiff[1:len(vdiff)].values)))
                    if i_diff < min_diff:
                        min_diff = i_diff
                        i_min = i
                if min_diff <= 1:
                    df_row = dat.df[dat.df[dat.time_col_string] == dive_df.loc[i_min, dat.time_col_string]].index.tolist()[0]

                    #point the IMU to the right point
                    dat.IMU_date = dat.df.loc[df_row,dat.time_col_string]
                    print(f"IMU Date: {dat.IMU_date}")

                    #point the vid to the right point
                    dat.frame = v_frame
                    dat.vid.set(1,dat.frame)
                    print(f"Video Frame: {dat.frame}")
                    Keyboard_functions.plot_frame(self,dat)
                    print(f"Video Start Date: {dat.vid_start_date}")
                    print(f"Video Frame Date: {dat.frame_date}")

                    #Set the time
                    Button_functions.set_time(dat)

                else:
                    print("could not find match")

        else:
            showinfo(title='Synch ERROR',message="Squash the video file first")

    def pce_navigate(self,dat):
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
            temp_ann = [var.get() for var in ann_vars if var.get() > 0]
            if not temp_ann:
                print("Select at least one annotation")
                return
            if not dat.video_loaded:
                print("Load a video first")
                return

            #Find where we are in the data
            idx = row_at_time(dat, dat.frame_date)

            #Get the selected annotations after (or before) the current point
            if sselect == 'next':
                temp_dat = dat.df.iloc[(idx+2):]
            else:
                temp_dat = dat.df.iloc[:max(idx-2, 0)]

            labels = pd.to_numeric(temp_dat[dat.current_label_col], errors='coerce')
            temp_dat = temp_dat[labels.isin(temp_ann)]
            print(str(len(temp_dat)) + " annotation present")
            if len(temp_dat) == 0:
                print("No more annotations in that direction")
                return

            #Choose the next available annotation and load its video if it is a different one
            pce_select = temp_dat.iloc[0] if sselect == 'next' else temp_dat.iloc[-1]
            vid_name = find_video_file(dat.wd, pce_select.vid) if pd.notna(pce_select.vid) else None
            if vid_name is not None and vid_name != os.path.basename(dat.vid1):
                dat.view_only = True
                dat.vid1 = dat.wd + "/" + vid_name
                Menu_functions_VIDEO.load_avi(self,dat)
                dat.view_only = False
            print("pce_vid: " + str(pce_select.vid))

            #Jump to the frame
            dat.frame = int(round(dat.frame + (pce_select[dat.time_col_string] - dat.frame_date).total_seconds()*dat.fps))
            dat.frame = min(max(dat.frame, 0), dat.frame_count - 1)
            #Find the row for the selected annotation
            idx = row_at_time(dat, pce_select[dat.time_col_string])

            #Update the plots
            dat.vid.set(1,dat.frame)
            Keyboard_functions.plot_frame(self,dat)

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
        for i in np.unique(pd.to_numeric(dat.df[dat.current_label_col], errors='coerce').dropna()):
            if i > 0: #We skip 0 annotation
                var = tk.DoubleVar(wa1, value = 0)
                ann_vars.append(var)
                tk.Checkbutton(wa1, text=i,variable=var, onvalue=i, offvalue=0 ).place(x = ix, y=iy)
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

class Menu_functions_EXPORT(Data_Frame):
    def export_events(self,dat):
        pre,ext = os.path.splitext(dat.filename)
        out_file = pre + "_OUT.csv"
        dat.df[dat.current_label_col] = pd.to_numeric(dat.df[dat.current_label_col],errors='coerce')
        label_cols = [col for col in dat.all_label_col if col in dat.df.columns]
        pce_out = dat.df[label_cols + ["vid","frame","vid_time","BEHAV"]]

        #Create a new window to show a prompt to wait
        wtemp = tk.Toplevel(self)
        wtemp.title("Saving data")
        wtemp.geometry("400x200")
        wtemp.attributes('-topmost',True)
        tk.Label(wtemp, text="Please wait - this may take a while").pack()
        self.update()
        pce_out.to_csv(out_file,index = False)
        wtemp.destroy()
        dat.bexported = True #Set flag
        print("DONE")

    def export_config(self):
        #Note: called with the data object as 'self'
        pre,ext = os.path.splitext(self.filename)

        temp = temp_Data_Frame()
        #Copy the settings that exist (some are only created once a video is loaded or dives are found)
        for attr in ("filename", "dive_num", "col_names", "vid1", "vid_last_date", "frame", "frame_count", "fps",
                     "vid_start_date", "frame_date", "date_set", "video_loaded", "wd", "v_num", "video_offset",
                     "vt_present", "vt"):
            if hasattr(self, attr):
                setattr(temp, attr, getattr(self, attr))

        out_file = pre + "_CONFIG.pkl"
        with open(out_file, 'wb') as outp:  # Overwrites any existing file.
            pickle.dump(temp, outp, pickle.HIGHEST_PROTOCOL)
        print("DONE")
        self.bconfig = True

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
            #Check to see which annotations were chosen
            selected = [var.get() for var in ann_vars if var.get()]
            if not selected:
                print("Select at least one annotation")
                return
            temp_ann = [float(s) for s in selected]

            #Create the folders for the images
            for s in selected:
                os.makedirs(dat.wd + "/PCE_images/" + s, exist_ok = True)

            #Rows to look at - all the data, or only the data covered by the current video
            if sselect == 'single':
                if not hasattr(dat, "vid_idx_start"):
                    print("Load and sync a video first")
                    return
                scope = dat.df.iloc[dat.vid_idx_start:dat.vid_idx_end]
            else:
                scope = dat.df
            labels = pd.to_numeric(scope[dat.current_label_col], errors='coerce')
            trows = scope.index[labels.isin(temp_ann)]

            print("Exporting images")
            #Check to see if a window has been chosen
            win = window.get()
            if win > 1:
                print('window: ' + str(win))
                temp_df = dat.df.copy() #holder of the df to expand the annotations to the desired window
                trows2 = [] #holder for the rows selected
                for row in trows:
                    label = temp_df.loc[row,dat.current_label_col]
                    #Export images before and/or after the annotation
                    if (dat.bpre.get() == 1) and  (dat.bpost.get() == 1):
                        first, last = row-win, row+win
                    elif dat.bpre.get() == 1:
                        first, last = row-win, row
                    elif dat.bpost.get() ==1:
                        first, last = row, row+win
                    #Revert to single image if before/after not specified
                    else:
                        print("Please select -before- and/or -after- if you want a window")
                        first, last = row, row
                    trows2.extend(range(first, last+1))
                    temp_df.loc[first:last+1,dat.current_label_col] = label

                #Keep only rows inside the data
                trows2 = [r for r in trows2 if 0 <= r < len(temp_df)]
                temp_dat = temp_df.iloc[trows2,:].reset_index()
            else:
                temp_dat = dat.df.loc[trows].reset_index()

            #Print the number of annotations found
            print(str(len(temp_dat)) + " annotations found")
            #Prompt user to make sure
            res = tk.messagebox.askyesno("Export images from ALL videos",str(len(temp_dat)) + " annotations found. "+"This may take some time. Continue?")
            if res:
                for row in range(len(temp_dat)):
                    vid_value = temp_dat.loc[row,"vid"]
                    frame_value = pd.to_numeric(temp_dat.loc[row,"frame"], errors='coerce')
                    #Skip rows that are not covered by a (synced) video
                    if pd.isna(vid_value) or str(vid_value) in ("", "NA") or pd.isna(frame_value):
                        continue
                    vid_full = find_video_file(dat.wd, vid_value)
                    if vid_full is None:
                        print("video not found: " + str(vid_value))
                        continue
                    frame = int(frame_value)
                    cap = cv2.VideoCapture(dat.wd +  "/"+ vid_full)
                    cap.set(1,frame)
                    s, image = cap.read()
                    filename = dat.wd +  "/PCE_images/" + label_text(temp_dat.loc[row,dat.current_label_col]) + "/" + str(vid_value) + "-" + str(frame) + ".jpg"
                    if s:
                        cv2.imwrite(filename, image)
                        print(filename)
                    else:
                        print("can't write" + filename)
                print("Done Exporting")

        tk.Button(wa1,text = "Export ALL", command = lambda:fall('all')).pack()
        tk.Button(wa1,text = "Export current", command = lambda:fall('single')).pack()

        #Set initial location for tickboxes (listing all available annotations)
        ix = 100
        iy = 50

        tk.Label(wa1, text="Select annotations").place(x = ix, y=0)
        #Loop over all annotations and create a tickbox as well as a variable storing the choices
        for i in np.unique(pd.to_numeric(dat.df[dat.current_label_col], errors='coerce').dropna()):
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
        tk.Label(wa1, text="Select window").place(x = ix, y=iy)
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
                print(f"{video_file} is not in vt.csv - skipped")
                continue
            filename = dat.wd +'/' + video_file
            print(filename)
            dat.vid1 = filename
            dat.video_name = video_file
            dat.vid = cv2.VideoCapture(dat.vid1)
            dat.fps = int(round(dat.vid.get(cv2.CAP_PROP_FPS)))
            dat.frame_count = int(dat.vid.get(cv2.CAP_PROP_FRAME_COUNT))
            if dat.fps <= 0:
                print(f"Could not read {video_file} - skipped")
                continue

            #Get the video start time
            dat.vid_last_date = read_video_last_date(dat)
            resolve_video_start(dat, video_file)
            dat.frame = 0
            dat.frame_date=dat.vid_start_date

            #First check if there are any dives
            last_row = len(dat.df) - 1
            dat.vid_idx_start = row_at_time(dat, dat.vid_start_date)
            dat.vid_idx_end = min(dat.vid_idx_start + int((dat.frame_count/dat.fps)*dat.frequency), last_row)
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

            dat.frame = 1
            dat.vid.set(1,dat.frame)

            while True:
                #Update the progress bar
                pb['value'] = (dat.frame/dat.frame_count)*100
                self.update()

                # Read a frame from the video
                ret, image = dat.vid.read()
                #Get the frame date and time
                frame_date = dat.vid_start_date + timedelta(seconds = float(dat.frame)/dat.fps)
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

                if (dat.frame >= dat.frame_count) or (dat.byolo == False):
                    print("end of video")
                    break
                dat.frame += 1

            w2.destroy()
            print("YOLO images exported for " + video_file)

class Menu_functions_ANNOTATE(Data_Frame):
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
        # Import behaviour labels from a BORIS export (csv) into the label     #
        # column (current_label_col, PCE by default).                          #
        # - START/STOP behaviours label every row between the start and stop   #
        # - POINT behaviours label a single row and overwrite START/STOP labels#
        # BORIS behaviours are text, the label column is numeric, so each      #
        # behaviour gets a number (set by the user, saved for next time).      #
        #########################################################################
        if not dat.df_loaded:
            showinfo(title='Import BORIS labels', message="Load the data first")
            return
        if dat.wd is None or not hasattr(dat, "vt"):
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

        #Start time and frame rate of every matched video (without loading them)
        print("Reading video start times...")
        self.update()
        all_clocks = video_clocks(dat)
        clocks = {v: c for v, c in all_clocks.items() if v in set(boris["_video"].dropna())}
        unsynced = [f"{v}: {how}" for v, (start, fps, how) in clocks.items() if how is not None]

        #Time of every event on the data clock
        usable = boris["_video"].isin(list(clocks.keys())) & boris["_frame"].notna() & boris["_type"].isin(["START", "STOP", "POINT"])
        ev = boris[usable].copy()
        ev["_when"] = [clocks[v][0] + pd.Timedelta(seconds = frame_seconds(dat, f, clocks[v][1])) for v, f in zip(ev["_video"], ev["_frame"])]
        ev["_row"] = rows_at_times(dat, ev["_when"]) if len(ev) else []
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
        codes_file = pre + "_BORIS_codes.csv"
        saved = {}
        if os.path.exists(codes_file):
            saved_df = pd.read_csv(codes_file)
            saved = dict(zip(saved_df["behaviour"].astype(str), saved_df["code"].astype(int)))
        next_code = max([0] + list(saved.values())) + 1
        defaults = {}
        for name, kind, n in behaviours:
            if name in saved:
                defaults[name] = saved[name]
            else:
                defaults[name] = next_code
                next_code += 1

        summary = (f"{len(ev)} events in {len(clocks)} videos will be imported into column '{dat.current_label_col}'.")
        if n_skipped:
            summary += f"\n{n_skipped} events skipped (video not in the video directory or no frame number)."
        if unmatched_names:
            summary += "\nVideos not found: " + ", ".join(sorted(unmatched_names)[:6]) + (" ..." if len(unmatched_names) > 6 else "")
        if unsynced:
            summary += ("\n\nNot synced yet - start times estimated (sync these videos for exact times):\n  " +
                        "\n  ".join(unsynced[:14]) + ("\n  ..." if len(unsynced) > 14 else ""))

        codes = ask_boris_codes(self, behaviours, defaults, summary, dat.current_label_col)
        if codes is None:
            print("BORIS import cancelled")
            return
        if dat.view_only == False:
            pd.DataFrame({"behaviour": list(codes.keys()), "code": list(codes.values())}).to_csv(codes_file, index = False)

        #Make sure the label column is numeric
        dat.df[dat.current_label_col] = pd.to_numeric(dat.df[dat.current_label_col], errors='coerce').fillna(0).astype(int)
        label_col = dat.df.columns.get_loc(dat.current_label_col)

        #START/STOP: pair each START with the next STOP of the same behaviour (in observation order)
        sort_cols = [c for c in (col_obs, col_time) if c is not None] or ["_when"]
        states = ev[ev["_type"].isin(["START", "STOP"])].sort_values(sort_cols + ["_when"], kind = "stable")
        group_cols = [c for c in (col_obs, col_subject) if c is not None] + ["_behaviour"]
        windows = []        #(start time, first row, last row, code)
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
                    if open_event["_row"] < 0 or e["_row"] < 0:
                        n_outside += 1
                    elif codes[name] > 0:
                        windows.append((open_event["_when"], int(open_event["_row"]), int(e["_row"]), codes[name]))
                    open_event = None
            if open_event is not None:
                n_unpaired += 1

        #Write the windows in time order (a window that starts later overwrites an overlap)
        for when, first, last, code in sorted(windows, key = lambda w: w[0]):
            first, last = min(first, last), max(first, last)
            dat.df.iloc[first:last+1, label_col] = code

        #POINT events overwrite the START/STOP labels
        points = ev[ev["_type"] == "POINT"]
        point_codes = points["_behaviour"].map(codes)
        inside = (points["_row"] >= 0) & (point_codes > 0)
        n_outside += int(((points["_row"] < 0) & (point_codes > 0)).sum())
        dat.df.iloc[points.loc[inside, "_row"].astype(int).values, label_col] = point_codes[inside].astype(int).values

        dat.bexported = False #New labels have not been exported yet
        if dat.current_label_col not in dat.all_label_col:
            dat.all_label_col.append(dat.current_label_col)

        report = (f"Imported {len(windows)} START/STOP periods and {int(inside.sum())} POINT events into '{dat.current_label_col}'.")
        if n_unpaired:
            report += f"\n{n_unpaired} START/STOP events without a partner were skipped."
        if n_outside:
            report += f"\n{n_outside} events fall outside the time range of the data and were skipped."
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
        #data file and its _OUT file) and a video sub-folder (2nd, holding the videos and vt.csv)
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
            #Find the vt file
            if not os.path.exists(vpath + "/vt.csv"):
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
        frame = 1
        dat.vid.set(1,frame)
        while True:
            # Read a frame from the video
            ret, image = dat.vid.read()

            pb['value'] = (frame/dat.frame_count)*100

            #Update the screen
            self.update()

            #Get the time of the frame and the matching row in the data
            frame_date = dat.vid_start_date + timedelta(seconds = float(frame)/dat.fps)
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

            if (frame >= dat.frame_count)  or (dat.byolo == False):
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

        #Timestamp sanity check: successive clips follow each other with no gap, so
        #the next clip should start where the current one ends (start + duration), and
        #the previous clip should end where the current one starts
        expected_start = None
        expected_end = None
        if current in videos:
            if step > 0:
                expected_start = dat.vid_start_date + pd.Timedelta(seconds = dat.frame_count / dat.fps)
            else:
                expected_end = dat.vid_start_date

        print(videos[i])
        Menu_functions_VIDEO.load_avi(self, dat, dat.wd + "/" + videos[i], expected_start = expected_start, expected_end = expected_end)

    def rst_video(self):
        self.frame = 0
    def save_image(self):
        s, self.image = self.vid.read()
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
                self.vid.set(1,self.frame)
                s, vframe = self.vid.read()
                if s:
                    result.write(vframe)
                self.vid.set(1,self.frame)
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
        self.vid.set(1,new_frame)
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
        res = tk.messagebox.askyesno("Time SYNC","You are about to sync to time to the chosen point. Proceed?")
        if res:
            apply_sync(dat)

    def annotate(self,dat,group = False):
        #Check to make sure annotations are numerical
        try:
            value = int(dat.key)
        except (TypeError, ValueError):
            messagebox.showwarning("Annotate", "Annotations must be whole numbers")
            return
        label_col = dat.df.columns.get_loc(dat.current_label_col)
        dat.bexported = False #Reset the PCE export flag
        if dat.annotate_selection.get():
            dat.df.iloc[dat.dive_min:dat.dive_max, label_col] = value
        else:
            dat.df.iloc[row_at_time(dat, dat.frame_date), label_col] = value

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
                Keyboard_functions.plot_frame(self,dat) #Plot the selected image
                self.update()

                dat.sub_max = dat.sub_max + 1
                dat.sub_min = dat.sub_min + 1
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
                dat.vid.set(1,dat.frame)
                Keyboard_functions.plot_frame(self,dat) #Plot the selected image
                self.update()

                dat.sub_max = dat.sub_max - 1
                dat.sub_min = dat.sub_min - 1

            dat.playing = False
        else:
            dat.playing = False
            self.update()

    def frame_fwd(self,dat):
        if dat.frame < dat.frame_count:
            dat.frame = dat.frame + 1
            dat.vid.set(1,dat.frame)
            Keyboard_functions.plot_frame(self,dat)

            #Move the plotted data window forwards
            if dat.sub_max < len(dat.df) - 1:
                dat.sub_max = dat.sub_max + 1
                dat.sub_min = dat.sub_min + 1
            dat.redraw_zoom(green_at = dat.frame_date)
            dat.redraw_audio(marker = True)

            self.update()

    def frame_bkwd(self,dat):
        if dat.frame > 0:
            #Move the plotted data window backwards
            if dat.sub_min > 2:
                dat.sub_min = dat.sub_min - 1
                dat.sub_max = dat.sub_max - 1
            dat.frame = dat.frame - 1
            dat.vid.set(1,dat.frame)
            Keyboard_functions.plot_frame(self,dat)
            self.update()

    def jump_frame(self,dat):
        #Jump the video to the point selected in the data (middle click or shift + left click)
        dat.frame = int(round(dat.frame + (dat.IMU_date - dat.frame_date).total_seconds()*dat.fps))
        dat.frame = min(max(dat.frame, 0), dat.frame_count - 1)
        dat.vid.set(1,dat.frame)
        Keyboard_functions.plot_frame(self,dat)

    def plot_frame(self,dat):

        dat.bconfig = False #Reset the config flag

        s, image = dat.vid.read()
        
        if s:

            time = float(dat.frame)/dat.fps
            if(dat.cam_type.get() == "LL"):
                time = (float(dat.frame)/dat.fps) - (0.05359 + 0.0000145 * dat.frame)
            else:
                time = float(dat.frame)/dat.fps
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

