import pandas as pd
import numpy as np

tabletmp = {}
table = {}
table["Example"] = [
    "Facility",
    "Beamline",
    "Instrument",
    "Energy",
    "Wavelength",
    "Optics",
    "Defocus",
    "Beam Size",
    "Scan Pattern",
    "Step Size",
    "Nr. of Frames",
    "Scan Area",
    "Geometry",
    "Detector distance",
    "Det. model",
    "Det. pixel size",
    "Exposure Time",
    "Raw Data Shape",
    "Cropped Shape",
    "Binning",
    "Data Shape",
    "Engine",
    "Iterations",
    "Probe Modes",
    "Figure",
    ]

# Example Template
ex0 = r"$\mathrm{0}$"
tabletmp[ex0] = [
    "-", # Facility
    "-", # Beamline
    "-", # Instrument
    r"\SI{1}{\electronvolt}", # Energy
    r"-", # Wavelength
    r"-", # Optics
    r"-", # Defocus
    r"-", # Beam Size
    "-", # Scan Pattern
    "-", # Step Size
    "-", # Nr. of Frames
    "-", # Scan Area
    "Far-field", # Geometry
    r"\SI{00}{\milli\meter}", # Det. Distance
    "-", # Detector
    r"\SI{0}{\micro\meter}", # Pixelsize
    r"\SI{0}{\milli\second}", # Exposure time
    r"2048x2048", # Raw Data Shape
    r"1024x1024", # Cropped Shape
    r"2x", # Binning
    r"512x512", # Data Shape
    r"-", # Engine
    r"-", # Iterations
    r"-", #Probe modes
    r"Fig. \ref{fig:}", # Figure
    ]

# Example 8
ex8 = r"$\mathrm{VIII}$"
table[ex8] = [
    "ANSTO-AS", # Facility
    "XFM", # Beamline
    "-", # Instrument
    r"\SI{10}{\kilo\electronvolt}", # Energy
    r"\SI{0.124}{\nano\meter}", # Wavelength
    r"KB mirrors", # Optics
    r"\SI{1.3}{\milli\meter}", # Defocus
    r"\SI{2}{\micro\meter}", # Beam Size
    "Snake", # Scan Pattern
    "\SI{260}{\\nano\meter}", # Step Size
    r"\num{1000000}{}", # Nr. of Frames
    "\hl{??}", # Scan Area
    "Far-field", # Geometry
    r"\SI{3.785}{\meter}", # Det. Distance
    "Eiger2 X 1M", # Detector
    r"\SI{75}{\micro\meter}", # Pixelsize
    r"\SI{10}{\milli\second}", # Exposure time
    r"1028x1062", # Raw Data Shape
    r"128x128", # Cropped Shape
    r"1x", # Binning
    r"128x128", # Data Shape
    r"ML", # Engine
    r"1000", # Iterations
    r"\hl{??}", #Probe modes
    r"Fig. \ref{fig:as_xfm_geosample_slide}", # Figure
    ]

# Example 9
ex9 = r"$\mathrm{IX}$"
table[ex9] = [
    "ESRF",
    "ID16a",
    "-",
    r"\SI{17}{\kilo\electronvolt}", # Energy
    r"\SI{0.073}{\nano\meter}", # Wavelength
    r"\hl{??}", # Optics
    r"\hl{??}", # Defocus
    r"\hl{??}", # Beam Size
    "\hl{??}", # Scan Pattern
    "\hl{??}", # Step Size
    "16", # Nr. of Frames
    "\hl{??}", # Scan Area
    "Near-field", # Geometry
    r"\hl{??}", # Det. Distance
    "\hl{??}", # Detector
    r"\hl{??}", # Pixelsize
    r"\hl{??}", # Exposure time
    r"\hl{??}", # Raw Data Shape
    r"\hl{??}", # Cropped Shape
    r"\hl{1x}", # Binning
    r"\hl{??}", # Data Shape
    r"DM+ML", # Engine
    r"\SI{20,000}{}+300", # Iterations
    r"\hl{1}", # Probe modes
    r"Fig. \ref{fig:esrf_id16_nf}", # Figure
    ]

# Example 10
ex10 = r"$\mathrm{X}$"
table[ex10] = [
    "PETRA III", # Facility
    "P10", # Beamline
    "GINIX", # Instrument
    r"\SI{7.6}{\kilo\electronvolt}", # Energy
    r"\SI{0.163}{\nano\meter}", # Wavelength
    r"Waveguide", # Optics
    r"\SI{3.77}{\milli\meter}", # Defocus
    r"\hl{??}", # Beam Size
    "Raster", # Scan Pattern
    r"\SI{1}{\micro\meter}", # Step Size
    "121", # Nr. of Frames
    "\hl{}", # Scan Area
    "Far-field", # Geometry
    r"\SI{5.03}{\meter}", # Det. Distance
    "Eiger2 X 4M", # Detector
    r"\SI{75}{\micro\meter}", # Pixelsize
    r"\SI{0}{\milli\second}", # Exposure time
    r"2068x2162", # Raw Data Shape
    r"\hl{??}", # Cropped Shape
    r"1x", # Binning
    r"\hl{??}", # Data Shape
    r"DM", # Engine
    r"300", # Iterations
    r"1", #Probe modes
    r"Fig. \ref{fig:p10_waveguide}", # Figure
    ]

# Example 11
ex11 = r"$\mathrm{XI}$"
table[ex11] = [
    "DLS", # Facility
    "ePSIC", # Beamline
    "E02", # Instrument
    r"\SI{1}{\electronvolt}", # Energy
    r"-", # Wavelength
    r"-", # Optics
    r"-", # Defocus
    r"-", # Beam Size
    "-", # Scan Pattern
    "-", # Step Size
    "-", # Nr. of Frames
    "-", # Scan Area
    "Far-field", # Geometry
    r"\hl{??}", # Det. Distance
    "MediPix3", # Detector
    r"\SI{55}{\micro\meter}", # Pixelsize
    r"\hl{??}", # Exposure time
    r"512x512", # Raw Data Shape
    r"\hl{??}", # Cropped Shape
    r"1x", # Binning
    r"\hl{??}", # Data Shape
    r"-", # Engine
    r"-", # Iterations
    r"1", #Probe modes
    r"Fig. \ref{fig:}", # Figure
    ]

# Example 12
ex12 = r"$\mathrm{XII}$"
table[ex12] = [
    "MAX IV", # Facility
    "NanoMAX", # Beamline
    "EH1", # Instrument
    r"\SI{8}{\kilo\electronvolt}", # Energy
    r"\SI{0.155}{\nano\meter}", # Wavelength
    r"KB mirrors", # Optics
    r"-", # Defocus
    r"\SI{1.5}{\micro\meter}", # Beam Size
    "Fermat spiral", # Scan Pattern
    r"\SI{500}{\nano\meter}", # Step Size
    "670", # Nr. of Frames
    r"12 x \SI{12}{\micro\meter}", # Scan Area
    "Far-field", # Geometry
    r"\SI{4.18}{\meter}", # Det. Distance
    "Eiger2 X 4M", # Detector
    r"\SI{75}{\micro\meter}", # Pixelsize
    r"\SI{2}{\second}", # Exposure time
    r"2068x2162", # Raw Data Shape
    r"\hl{512x512}", # Cropped Shape
    r"\hl{1x}", # Binning
    r"\hl{512x512}", # Data Shape
    r"3PIE", # Engine
    r"500", # Iterations
    r"\hl{1}", #Probe modes
    r"Fig. \ref{fig:maxiv_nanomax_multislice}", # Figure
    ]

# Example 13
ex13 = r"$\mathrm{XIII}$"
table[ex13] = [
    "PETRA III", # Facility
    "P06", # Beamline
    "-", # Instrument
    r"\SI{13}{\kilo\electronvolt}", # Energy
    r"\SI{0.095}{\nano\meter}", # Wavelength
    r"Lens array", # Optics
    r"-", # Defocus
    r"-", # Beam Size
    "Raster", # Scan Pattern
    r"300, \SI{350}{\nano\meter}", # Step Size
    "101 x 101", # Nr. of Frames
    "30 x \SI{35}{\micro\meter}", # Scan Area
    "Far-field", # Geometry
    r"\SI{3.265}{\meter}", # Det. Distance
    "Eiger2 X 4M", # Detector
    r"\SI{75}{\micro\meter}", # Pixelsize
    r"\SI{85}{\milli\second}", # Exposure time
    r"2068x2162", # Raw Data Shape
    r"256x256", # Cropped Shape
    r"1x", # Binning
    r"256x256", # Data Shape
    r"DM+ML", # Engine
    r"500+5500", # Iterations
    r"1", #Probe modes
    r"Fig. \ref{fig:p06_multibeam_3x2}", # Figure
    ]

# Example 14
ex14 = r"$\mathrm{XIV}$"
table[ex14] = [
    "PETRA", # Facility
    "P06", # Beamline
    "Microprobe", # Instrument
    r"\SI{12}{\kilo\electronvolt}", # Energy
    r"\SI{0.103}{\nano\meter}", # Wavelength
    r"\hl{??}", # Optics
    r"\hl{??}", # Defocus
    r"\hl{??}", # Beam Size
    "Raster", # Scan Pattern
    r"\SI{14}{\nano\meter}, \SI{310}{\nano\meter}", # Step Size
    r"\num{3840}", # Nr. of Frames
    "3.3 x \SI{4.8}{\micro\meter}", # Scan Area
    "Far-field", # Geometry
    r"\SI{8.24}{\meter}", # Det. Distance
    "Eiger2 X 4M", # Detector
    r"\SI{75}{\micro\meter}", # Pixelsize
    r"\SI{42.5}{\milli\second}", # Exposure time
    r"2068x2162", # Raw Data Shape
    r"1024x1024", # Cropped Shape
    r"1x", # Binning
    r"1024x1024", # Data Shape
    r"DM+ML", # Engine
    r"500+5500", # Iterations
    r"4", #Probe modes
    r"Fig. \ref{fig:p06_mirror_scan}", # Figure
    ]


df = pd.DataFrame(table)
st = df.style.hide(axis="index")
lt = st.to_latex(
    caption="Application examples $\mathrm{VIII}$ to $\mathrm{XIV}$: Detailed overview of experiment and reconstruction parameters.",
    position_float="centering",
    hrules=True,
    column_format="lccccccc",
    label="tab:examples2",
)

print(lt.replace("\\begin{table}","").replace("\end{table}", ""))
    


