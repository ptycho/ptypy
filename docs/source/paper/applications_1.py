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
    "X-field", # Geometry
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
    r"-", # Probe modes
    r"Fig. \ref{fig:}", # Figure
    ]

# Example 1
ex1 = r"$\mathrm{I}$"
table[ex1] = [
    "DLS", # Facility
    "I08", # Beamline
    "I08-1", # Instrument
    r"\SI{725}{\electronvolt}", # Energy
    r"-", # Wavelength
    r"-", # Optics
    r"-", # Defocus
    r"-", # Beam Size
    "-", # Scan Pattern
    "-", # Step Size
    "-", # Nr. of Frames
    "-", # Scan Area
    "Far-field", # Geometry
    r"\SI{72}{\milli\meter}", # Det. Distance
    "AXIS-SXR", # Detector
    r"\SI{11}{\micro\meter}", # Pixelsize
    r"\SI{40}{\milli\second}", # Exposure time
    r"2048x2048", # Raw Data Shape
    r"1024x1024", # Cropped Shape
    r"2x", # Binning
    r"512x512", # Data Shape
    r"DM+ML", # Engine
    r"1000", # Iterations
    r"1", #Probe modes
    r"Fig. \ref{fig:dls_i08_fe_particles}", # Figure
    ]

# Example 2
ex2 = r"$\mathrm{II}$"
table[ex2] = [
    "MAX IV",
    "SoftiMAX",
    "CHIARA",
    r"\SI{853}{\electronvolt}", # Energy
    r"\SI{1.454}{\nano\meter}", # Wavelength
    r"FZP", # Optics
    r"\SI{20}{\micro\meter}", # Defocus
    r"\SI{1}{\micro\meter}", # Beam Size
    "Fermat spiral", # Scan Pattern
    r"\SI{140}{\nano\meter}", # Step Size
    r"\num{3285}", # Nr. of Frames
    "8 x \SI{8}{\micro\meter}", # Scan Area
    "Far-field", # Geometry
    r"\SI{70}{\milli\meter}", # Det. Distance
    "LGAD Eiger2", # Detector
    r"\SI{75}{\micro\meter}", # Pixelsize
    r"\SI{10}{\milli\second}", # Exposure time
    r"\hl{512x512}", # Raw Data Shape
    r"\hl{512x512}", # Cropped Shape
    r"\hl{1x}", # Binning
    r"\hl{512x512}", # Data Shape
    r"DM+ML", # Engine
    r"2000+4000", # Iterations
    r"4", # Probe modes
    r"Fig. \ref{fig:maxiv_softimax_star}", # Figure
    ]

# Example 3
ex3 = r"$\mathrm{III}$"
table[ex3] = [
    "DLS", # Facility
    "I13-1", # Beamline
    "-", # Instrument
    r"\SI{9.7}{\kilo\electronvolt}", # Energy
    r"\SI{0.128}{\nano\meter}", # Wavelength
    r"FZP", # Optics
    r"\SI{14}{\milli\meter}", # Defocus
    r"\SI{13}{\micro\meter}", # Beam Size
    "Snake", # Scan Pattern
    r"\hl{{\SI{4}{\micro\meter}}}", # Step Size
    r"\num{1260}", # Nr. of Frames
    r"\hl{??}", # Scan Area
    "Far-field", # Geometry
    r"\SI{14.65}{\meter}", # Det. Distance
    "MediPix3", # Detector
    r"\SI{55}{\micro\meter}", # Pixelsize
    r"\hl{{\SI{0}{\milli\second}}}", # Exposure time
    r"\hl{??}", # Raw Data Shape
    r"512x512", # Cropped Shape
    r"1x", # Binning
    r"512x512", # Data Shape
    r"ePIE,sDR,ML", # Engine
    r"500", # Iterations
    r"1", #Probe modes
    r"Fig. \ref{fig:dls_i13_butterfly}", # Figure
    ]

# Example 4
ex4 = r"$\mathrm{IV}$"
table[ex4] = [
    "MAX IV", # Facility
    "MicroMAX", # Beamline
    "-", # Instrument
    r"\SI{11.7}{\kilo\electronvolt}", # Energy
    r"\SI{0.106}{\nano\meter}", # Wavelength
    r"\hl{??}", # Optics
    r"\hl{??}", # Defocus
    r"\hl{??}", # Beam Size
    "Raster", # Scan Pattern
    r"\SI{200}{\nano\meter}", # Step Size
    r"\num{89999}", # Nr. of Frames
    "60 x \SI{60}{\micro\meter}", # Scan Area
    "Far-field", # Geometry
    r"\SI{3.35}{\meter}", # Det. Distance
    "Eiger 1M", # Detector
    r"\SI{75}{\micro\meter}", # Pixelsize
    r"\SI{19.8}{\milli\second}", # Exposure time
    r"\hl{1024x1024}", # Raw Data Shape
    r"128x128", # Cropped Shape
    r"1x", # Binning
    r"128x128", # Data Shape
    r"ePIE", # Engine
    r"2500", # Iterations
    r"4", #Probe modes
    r"Fig. \ref{fig:micromax_plantcell}", # Figure
    ]

# Example 5
ex5 = r"$\mathrm{V}$"
table[ex5] = [
    "DLS", # Facility
    "I14", # Beamline
    "-", # Instrument
    r"\SI{12}{\kilo\electronvolt}", # Energy
    r"\SI{0.103}{\nano\meter}", # Wavelength
    r"KB mirrors", # Optics
    r"\SI{800}{\micro\meter}", # Defocus
    r"\hl{??}", # Beam Size
    "Raster", # Scan Pattern
    "\hl{??}", # Step Size
    r"\num{200000}", # Nr. of Frames
    "\hl{??}", # Scan Area
    "Far-field", # Geometry
    r"\SI{00}{\milli\meter}", # Det. Distance
    "Medipix3", # Detector
    r"\SI{55}{\micro\meter}", # Pixelsize
    r"\hl{{\SI{0}{\milli\second}}}", # Exposure time
    r"512x512", # Raw Data Shape
    r"128x128", # Cropped Shape
    r"1x", # Binning
    r"128x128", # Data Shape
    r"DM", # Engine
    r"300", # Iterations
    r"1", #Probe modes
    r"Fig. \ref{fig:dls_i14_test_target}", # Figure
    ]

# Example 6
ex6 = r"$\mathrm{VI}$"
table[ex6] = [
    "MAX IV", # Facility
    "CoSAXS", # Beamline
    "-", # Instrument
    r"\SI{6.84}{\electronvolt}", # Energy
    r"\SI{0.181}{\nano\meter}", # Wavelength
    r"\hl{??}", # Optics
    r"\hl{??}", # Defocus
    r"\hl{??}", # Beam Size
    "Fermat spiral", # Scan Pattern
    "\SI{5}{\micro\meter}", # Step Size
    "\SI{77}{}", # Nr. of Frames
    "40 x \SI{40}{\micro\meter}", # Scan Area
    "Far-field", # Geometry
    r"\SI{14.972}{\meter}", # Det. Distance
    "Eiger2 X 4M", # Detector
    r"\SI{75}{\micro\meter}", # Pixelsize
    r"\SI{1}{\second}", # Exposure time
    r"2068x2162", # Raw Data Shape
    r"1792x1792", # Cropped Shape
    r"1x", # Binning
    r"1792x1792", # Data Shape
    r"DM+ML", # Engine
    r"2000+1000", # Iterations
    r"3", #Probe modes
    r"Fig. \ref{fig:maxiv_cosaxs}", # Figure
    ]

# Example 7
ex7 = r"$\mathrm{VII}$"
table[ex7] = [
    "ANSTO-AS", # Facility
    "XFM", # Beamline
    "-", # Instrument
    r"\SI{10}{\kilo\electronvolt}", # Energy
    r"\SI{0.124}{\nano\meter}", # Wavelength
    r"KB mirrors", # Optics
    r"\SI{1.3}{\milli\meter}", # Defocus
    r"\SI{2}{\micro\meter}", # Beam Size
    "Snake", # Scan Pattern
    r"\SI{260}{\nano\meter}", # Step Size
    r"\num{700000}", # Nr. of Frames
    "159 x \SI{294}{\micro\meter}", # Scan Area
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
    r"Fig. \ref{fig:as_xfm_geosample}", # Figure
    ]


df = pd.DataFrame(table)
st = df.style.hide(axis="index")
lt = st.to_latex(
    caption="Application examples $\mathrm{I}$ to $\mathrm{VII}$: Detailed overview of experiment and reconstruction parameters",
    position_float="centering",
    hrules=True,
    column_format="lccccccc",
    label="tab:examples1",
)

print(lt.replace("\\begin{table}","").replace("\end{table}", ""))
    


