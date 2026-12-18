
import tkinter as tk

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import pandas as pd
from datetime import timedelta
import time
import numpy as np
from pytz import utc

# Window to print debugging messages to
class DebugWindow():
    def __init__(self, textbox):
        self.textbox = textbox
    def write(self,text):
        self.textbox.insert(tk.END,text)
        self.textbox.see(tk.END)
    def flush(self):
        pass
    #DebugWindow end

#This is a temporary data frame used when exporting the config file
class temp_Data_Frame:
    def __init__(self):
        pass

class Data_Frame:
    def __init__(self,sub_min = 0, sub_max = 1000):
        #Input data information
        self.filename = "" #Path to INPUT file
        self.out_filename = ""   #Path to OUTPUT file
        self.col_names = ["None"]#Column names of the dataset
        self.p_cols = [2,3,4] #Which columns should be plotted - Default is the order of the AxyTrek tags
        self.time_col_string = "Timestamp"
        self.IMU_date = 0        #Flag to show if the date has been set
        self.smooth = 1          #Should the data be smoothed? 1- Yes, 0 - No
        self.frequency = 24      #Sampling frequency of the data
        #Basic data navigation
        self.sub_min = sub_min  #Pointer to the FIRST datapoint to be plotted
        self.sub_max = sub_max  #Pointer to the LAST datapoint to be plotted
        self.zoom_idx = -1      #Pointer to the selected data point (green line - middle mouse button)
        self.zoom_ipick = 0     #Holder for a point selected by the user
        #Frame line: solid green line on the zoom plot at the time of the video frame shown. It is drawn on its own
        #(blitting) over a saved copy of the plot, so it can move on every frame without redrawing the plot.
        self.frame_time = None  #Time of the video frame shown (data clock)
        self.frame_line = None
        self.zoom_bg = None     #Saved copy of the zoom plot without the frame line
        self.frame_line_shown = 0.0   #When the frame line was last moved (during playback it moves 10 times a second)
        self.zoom_int = 1       #Interval for plots (i.e. interval between points - this will increase with more data to assist plotting)
        self.current_label_col = "PCE"
        self.all_label_col = ["PCE"]
        #Audio
        self.aud_min = 0
        self.aud_max = 16000

        #Dive analysis
        self.dive_max_ipick = 0
        self.dive_min_ipick = 0
        self.dive_max = 0
        self.dive_min = 0

        #Flags
        self.audio_present = False         #Flag to see if audio is loaded
        self.video_loaded = False          #Flag to see if video has been loaded
        self.df_loaded = False             #Flag to see if data has been loaded
        self.video_only = False            #True when labelling videos without TS data (placeholder data is shown)
        self.video_only_videos = []        #Videos covered by the placeholder data
        self.dives_loaded = False          #Flag to see if dives have been loaded
        self.out_file_loaded = False       #Flag to see if OUT file have been loaded
        self.bwd_set = False               #video directory set?
        self.bplot = False                 #Data plotted?
        self.bexported = True              #Has the OUT file been exported?
        self.bconfig = False               #Has the config file been saved?
        self.view_only = False             #if True - no changes are allowed to the annotations
        self.bdives = False                #Flag to show that dives are being calculated
        self.date_set = 0                  #Flag to see if the video and data times have been synched at any point
        self.vid_date_set= 0               #Flag to see if the video and data times have been synched for the CURRENT video clip
        self.playing = False               #Flag to see if the video is currently playing
        self.yolo_loaded = 0               #Check if a YOLO model is loaded or not
        self.squash_loaded = False         #Check if the squashed image is loaded

        #Video analysis
        self.frame = -1                   #Keeping track of the current video frame
        self.video_offset = timedelta(0)  #Offset in time between the video and accompanying data
        self.wd = None             #path to the location of the video files
        self.v_num = 0                    #Video number (i.e. file number in the working directory)
        self.vt_present = False           #Is the vt (video times) file present in the working directory
        self.video_width = 932            #Plotting resolution (width in pixels)
        self.playback_speed = 24          #adjustable playback speed - in frames per second (adjusted with slider)
        self.bright = 0                   #Brighten image - 0 = no; 1 = yes
        self.bsquash = True               #Is the squased image present?
        self.key = 0                      #Holder for the key being pressed on the keyboard
        self.cam_type = tk.StringVar(value="ZS")              #Camera type - the default is Zoolog Solutions camera
        
        #Variables used in interactive widgets (e.g. sliders, or checkboxes)
        self.annotate_selection = tk.BooleanVar()      #Checkbox menu to decide if a single point should be annotated
        self.norm = tk.IntVar()                     #Checkbox for normalization of data
        self.blur1 = tk.IntVar()#.set(13)           #Slider1 for blurring
        self.blur2 = tk.IntVar()#.set(13)           #Slider2 for blurring
        self.canny1 = tk.IntVar()#.set(6)           #Slider1 for canny edge detection threshold
        self.canny2 = tk.IntVar()#.set(1)           #Slider2 for canny edge detection threshold
        self.lulu1 = tk.IntVar()#.set(1)            #Slider1 for LULU filter
        self.lulu2 = tk.IntVar()#.set(1)            #Slider2 for LULU filter
        self.img_blur = tk.IntVar()                 #Checkbox for image blurring
        self.img_th = tk.IntVar()                   #Checkbox for image thresholding
        self.img_edge = tk.IntVar()                 #Checkbox for edge detection
        self.img_bright = tk.IntVar()               #Checkbox for brightning of image
        self.horison_detect = tk.BooleanVar()       #Menu checkbox to see if the horizon should be estimated


    #########################################################
    # Shared plotting helpers (used by the mouse, keyboard  #
    # and menu functions so the drawing code lives in one   #
    # place)                                                #
    #########################################################
    def clamp_window(self):
        #Keep the zoom window (sub_min:sub_max) inside the data
        last_row = len(self.df) - 1
        if self.sub_min > self.sub_max:
            self.sub_min, self.sub_max = self.sub_max, self.sub_min
        self.sub_min = int(min(max(self.sub_min, 0), last_row))
        self.sub_max = int(min(max(self.sub_max, 0), last_row))
        #Make sure no more than 2000 data points are plotted
        if (self.sub_max - self.sub_min) > 2000:
            self.zoom_int = round((self.sub_max - self.sub_min)/2000)
        else:
            self.zoom_int = 1

    scaled_plot_cols = ()     #columns plotted scaled 0-1 (the video frame metrics - set by VANTAGE_FUNCTIONS)

    def plot_columns(self, ax, rows):
        #Plot each selected column (p_cols) against time for the given row positions, skipping NA values.
        #Video frame metrics are scaled 0-1 over the whole data (raw values stay in the data), and their line
        #breaks where no video covers the data.
        x_all = self.df.iloc[rows, self.time_col]
        for col in self.p_cols:
            name = self.df.columns[col]
            if name in self.scaled_plot_cols:
                #Range: 0.5-99.5 % of the values (set with the metrics), else the whole range; clipped to 0-1
                lo, hi = getattr(self, "plot_ranges", {}).get(name, (None, None))
                if lo is None:
                    whole = pd.to_numeric(self.df.iloc[:, col], errors = "coerce")
                    lo, hi = whole.min(), whole.max()
                if pd.isna(lo):
                    continue      #no video covers the data (yet)
                y = ((pd.to_numeric(self.df.iloc[rows, col], errors = "coerce") - lo) / (hi - lo if hi > lo else 1)).clip(0, 1)
                ax.plot(x_all, y, label = f"{name} (0-1)")
                continue
            y_data = self.df.iloc[rows, col]
            non_na_mask = ~y_data.isna()
            ax.plot(x_all[non_na_mask], y_data[non_na_mask], label=self.df.columns[col])

    def redraw_zoom(self, green_at = None):
        #Redraw the zoom plot for the current window (sub_min:sub_max)
        self.ax_zoom.cla()
        self.plot_columns(self.ax_zoom, np.arange(self.sub_min, self.sub_max, self.zoom_int))
        self.ax_zoom.legend(loc='center left', bbox_to_anchor=(0.9, 0.5))
        #Green line - either the given time, or the last selected point if it is in view
        #(dashed: the solid green line is the video frame shown - see follow_frame)
        if green_at is not None:
            self.vline3 = self.ax_zoom.axvline(x = green_at, color = 'green', linestyle = '--')
        elif self.sub_min < self.zoom_idx < self.sub_max:
            self.vline3 = self.ax_zoom.axvline(x = self.zoom_ipick, color = 'green', linestyle = '--')
        #Blue/red lines - the marked selection (dive_min/dive_max) if it is in view
        if self.sub_min < self.dive_max < self.sub_max:
            self.vline4 = self.ax_zoom.axvline(x = self.dive_max_ipick, color = 'blue')
        if self.sub_min < self.dive_min < self.sub_max:
            self.vline5 = self.ax_zoom.axvline(x = self.dive_min_ipick, color = 'red')
        self.figure_zoom.canvas.draw()

    def on_zoom_draw(self, event = None):
        #After every full draw of the zoom plot: save a copy of it (without the frame line), then draw the frame line
        canvas = self.figure_zoom.canvas
        self.zoom_bg = canvas.copy_from_bbox(self.figure_zoom.bbox)
        if self.frame_line is None or self.frame_line not in self.ax_zoom.lines:
            #The zoom plot was cleared - make the line again (added as an artist, so it does not change the axis limits)
            self.frame_line = Line2D([0, 0], [0, 1], transform = self.ax_zoom.get_xaxis_transform(),
                                     color = 'green', linewidth = 1.5, animated = True)
            self.ax_zoom.add_artist(self.frame_line)
        self._draw_frame_line()

    def _frame_in_view(self):
        if self.frame_time is None:
            return False
        times = self.df.iloc[:, self.time_col]
        return times.iloc[self.sub_min] <= self.frame_time <= times.iloc[self.sub_max]

    def _draw_frame_line(self):
        if not self._frame_in_view():
            return
        x = mdates.date2num(pd.Timestamp(self.frame_time).to_pydatetime())
        self.frame_line.set_xdata([x, x])
        self.ax_zoom.draw_artist(self.frame_line)

    def follow_frame(self, when):
        #Show the time of the video frame (when) on the zoom plot. If it is outside the plotted data, the zoom
        #window (same width) is centred on it and the plot redrawn; otherwise only the line is moved (fast,
        #so this can run on every frame during playback).
        if not self.df_loaded or getattr(self, "figure_zoom", None) is None or when is None or pd.isna(when):
            return
        self.frame_time = when
        try:
            if not self._frame_in_view():
                times = self.df.iloc[:, self.time_col]
                row = int(times.searchsorted(when))
                width = self.sub_max - self.sub_min
                old = (self.sub_min, self.sub_max)
                self.sub_min = row - width // 2
                self.sub_max = self.sub_min + width
                if self.sub_min < 0:
                    self.sub_min, self.sub_max = 0, width
                self.clamp_window()
                if (self.sub_min, self.sub_max) != old:
                    self.redraw_zoom()          #the frame line is drawn after the redraw (on_zoom_draw)
                    self.redraw_main_lines()
                return
            if self.zoom_bg is None or self.frame_line is None or self.frame_line not in self.ax_zoom.lines:
                self.figure_zoom.canvas.draw()
                return
            #During playback the line moves 10 times a second (moving it on every frame slows playback down)
            now = time.monotonic()
            if self.playing and now - self.frame_line_shown < 0.1:
                return
            self.frame_line_shown = now
            canvas = self.figure_zoom.canvas
            canvas.restore_region(self.zoom_bg)
            self._draw_frame_line()
            canvas.blit(self.ax_zoom.bbox)
        except (AttributeError, IndexError, TypeError, ValueError, tk.TclError) as e:
            print("Could not show the frame on the data:", e)

    def redraw_main_lines(self):
        #Move the red lines on the main plot to the edges of the zoom window
        for name in ("vline1", "vline2"):
            try:
                getattr(self, name).remove()
            except (AttributeError, ValueError, NotImplementedError):
                pass
        self.vline1 = self.ax_main.axvline(x = self.df.iloc[self.sub_min,self.time_col],color = 'red')
        self.vline2 = self.ax_main.axvline(x = self.df.iloc[self.sub_max,self.time_col],color = 'red')
        self.figure_main.canvas.draw()

    def redraw_audio(self, marker = False):
        #Update the audio plot around the current video frame (marker = red line at the current frame)
        if self.audio_present == True:
            self.sub_window = self.sub_max - self.sub_min
            self.aud_window = int((self.sub_window*640)/2)
            self.aud_point = int(self.frame*640)
            if self.frame > 1:
                self.aud_min = self.aud_point - self.aud_window
            else:
                self.aud_min = self.aud_point
            self.aud_max = self.aud_point + self.aud_window
            self.ax_audio.cla()
            self.ax_audio.plot(self.audio.iloc[np.arange(self.aud_min,self.aud_max,10),1],self.audio.iloc[np.arange(self.aud_min,self.aud_max,10),0])
            if marker:
                self.vline_aud = self.ax_audio.axvline(x = self.audio.iloc[self.aud_point,1],color = 'red')
            self.figure_audio.canvas.draw()

    def select_point(self, when):
        #Select a time on the data, as a middle click does: the dashed green line, and the point SYNC matches
        #the current video frame to (IMU_date)
        self.IMU_date = when
        self.zoom_idx = int((np.abs(self.df.iloc[:,self.time_col] - when)).argmin())
        self.zoom_ipick = pd.Timestamp(when).floor("us").to_pydatetime()

    def nearest_row(self, event):
        #Row position and time in the data closest to a mouse click on a plot
        ipick = mdates.num2date(event.xdata,utc)
        idx = (np.abs(self.df.iloc[:,self.time_col] - ipick)).argmin()
        return idx, ipick

    #########################################################
    # Mouse events                                          #
    #########################################################
    def main_zoom(self,event):
        if event.xdata is None: #Click outside the axes
            return
        idx, ipick = self.nearest_row(event)
        if event.button == 3: #RIGHT
            self.sub_max = idx
            try:
                self.vline2.remove()
            except (AttributeError, ValueError, NotImplementedError):
                pass
            self.vline2 = self.ax_main.axvline(x = ipick,color = 'red')
        elif event.button == 1: #LEFT
            self.sub_min = idx
            try:
                self.vline1.remove()
            except (AttributeError, ValueError, NotImplementedError):
                pass
            self.vline1 = self.ax_main.axvline(x = ipick,color = 'red')
        elif event.button == 2:
            self.IMU_date = self.df.iloc[idx,self.time_col]
            self.zoom_idx = idx
            self.zoom_ipick = ipick

        self.figure_main.canvas.draw()   #Redraw the figure

        #Make sure the ranges stays within bounds of the dataframe
        if self.sub_min > self.sub_max and self.sub_max == 0:
            self.sub_max = self.sub_min
        self.clamp_window()
        self.redraw_zoom()

    def zoom_zoom(self,event):
        if event.xdata is None: #Click outside the axes
            return
        idx, ipick = self.nearest_row(event)

        #Print the frame data to the debug window
        print(f"{self.df.iloc[:,self.time_col].name}: {self.df.iloc[idx,self.time_col]}")
        for col in self.p_cols:
            print(f"{self.df.iloc[:,col].name}: {self.df.iloc[idx,col]}")

        if event.button == 3: #RIGHT
            dive_max_hold = self.dive_max
            dive_max_ipick_hold = self.dive_max_ipick
            self.dive_max = idx
            self.dive_max_ipick = ipick
            if self.dive_min_ipick == 0:
                self.dive_min_ipick = self.dive_max_ipick
                self.dive_min = self.dive_max

            elif self.dive_min > self.dive_max:
                self.dive_min = self.dive_max
                self.dive_min_ipick = self.dive_max_ipick
                self.dive_max = dive_max_hold
                self.dive_max_ipick = dive_max_ipick_hold

        elif event.button == 1 and event.key != 'shift': #LEFT
            dive_min_hold = self.dive_min
            dive_min_ipick_hold = self.dive_min_ipick
            self.dive_min = idx
            self.dive_min_ipick = ipick

            if self.dive_max_ipick == 0:
                self.dive_max_ipick = self.dive_min_ipick
                self.dive_max = self.dive_min

            elif self.dive_min > self.dive_max:
                self.dive_max = self.dive_min
                self.dive_max_ipick = self.dive_min_ipick
                self.dive_min = dive_min_hold
                self.dive_min_ipick = dive_min_ipick_hold

        elif event.button == 2 or (event.button == 1 and event.key == 'shift'):
            self.IMU_date = self.df.iloc[idx,self.time_col]
            #Centre a 100-point window on the selected point (kept inside the data)
            self.sub_min = idx - 50
            self.sub_max = idx + 50
            self.zoom_ipick = ipick
            self.zoom_idx = idx
            self.clamp_window()
            self.zoom_int = 1

        self.figure_main.canvas.draw()   #Redraw the figure
        self.redraw_zoom()
        self.redraw_audio()

    def zoom_scroll(self,event):
        if event.button == 'up': #When scrolling up - zoom in
            self.sub_min = self.sub_min + 100
            self.sub_max = self.sub_max - 100
            if (self.sub_max - self.sub_min) < 100:
                self.sub_min = self.sub_min -100
                self.sub_max = self.sub_max + 100
        elif event.button == 'down': #When scrolling down - zoom out
            self.sub_min = self.sub_min - 100
            self.sub_max = self.sub_max + 100
        else:
            return

        #Redraw the main and zoom figures with the updated ranges
        self.clamp_window()
        self.redraw_zoom()
        self.redraw_main_lines()
        self.redraw_audio()

    def audio_scroll(self, event):
        pass

    def audio_zoom(self, event):
        pass
