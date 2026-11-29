import streamlit as st

from sslab import ui

ui.page("Model & equations", "What the app computes, block by block, and the assumptions behind each block.")
st.markdown(r"""
#### 1 · Dust and the PV cell
Transmittance of the dust layer at wavelength $\lambda$: 12 site fits of Smestad et al. (2020),
$\tau(\lambda)=\exp(-\beta\lambda^{-\alpha})+\gamma$, plus three dusts computed with Mie theory (desert sand, cement,
grime). The loading is scaled as $\tau_s(\lambda)=\exp(-s\,\delta(\lambda))$ with $\delta=-\ln\tau_{ref}$.
The quantity the sensor must report is the soiling ratio of a crystalline-silicon PV cell under the AM1.5 spectrum:

$$SR=\frac{\int E_{AM1.5}(\lambda)\,S_{Si}(\lambda)\,\tau(\lambda)\,d\lambda}{\int E_{AM1.5}(\lambda)\,S_{Si}(\lambda)\,d\lambda},\qquad L=1-SR$$

#### 2 · LEDs and geometry
Ohno (2005) LED spectra; beam $I(\theta)=I_0\cos^m\theta$ with $m=\ln 0.5/\ln\cos\theta_{1/2}$ from the viewing angle;
irradiance on a 1 mm grid of each cell; the optional paper sheet is a Lambertian re-emitter with 45 % transmission.
LED current $(5\,\mathrm{V}-V_f-0.2\,\mathrm{V})/R$; power and peak shift with temperature.

#### 3 · Series-strip solar cell
Each strip: $I=I_{ph}-I_0\left(e^{V/nV_t}-1\right)-V/R_{sh}$, solved exactly with the Wright-ω function; the strips are in
series and loaded by $R_L$: $\sum_k V_k(I)=I\,R_L$. $I_0$ from the sun ratings ($V_{oc}$, $I_{sc}$). Checked against
LTspice and ngspice within 0.12 %.

#### 4 · ADS1115 and averaging
1 code = FSR/32768. Analogue noise from the datasheet table (TI SBAS444E), scaled with $\sqrt{\text{data rate}}$.
Mean of $N$ quantised samples: $\sigma^2=\sigma_a^2/N+\tfrac{q^2}{12}\left[r+(1-r)/N\right]$ with
$r=\exp(-2\pi^2\sigma_a^2/q^2)$ (Widrow): without enough noise, averaging cannot beat the quantisation.
LED intensity noise from the 5 V supply: $\sigma_P/P=\sigma_{rail}/(5\,\mathrm{V}-V_f-0.2\,\mathrm{V})$.

#### 5 · Firmware
$\tau_i=\dfrac{S_i/M_i}{S_{i,0}/M_{i,0}}\big/\left(1+c_i\,\Delta T\right)$ for each LED (test $S$, monitor $M$, clean
baseline 0, DS18B20 correction). Three-parameter Ångström fit through the three LEDs (Levenberg-Marquardt), then the
SR integral above. Single-LED estimators: $L=k\,(1-\tau_i)$ with one factory factor $k$.

#### 6 · Performance figures
- **Worst error / DustIQ limit**: $\max_L \big(|\hat L-L|+2\sigma\big)/(1\,\%+0.1L)$; below 1 meets the Kipp & Zonen DustIQ specification.
- **Detection limit**: $3\sigma$ of the reported loss on a clean cell.
- **Channel sensitivity**: change of the net test-cell voltage per percentage point of loss.
- **Elasticity**: $\partial\ln y/\partial\ln x$ around the current design.

#### Main assumptions
LED powers and cell shunt resistances are estimates until measured on the prototype; dust spectra come from published fits
and Mie models, not from the bench dusts themselves; the temperature coefficient of the firmware is assumed known within 10 %.

#### References
Smestad et al., *Sci. Rep.* 10, 58 (2020) · Kipp & Zonen, *DustIQ Operational Manual* V3 · Fernández-Solas et al., *Solar Energy* 241 (2022) ·
Micheli et al., *SOLMAT* 212 (2020) · Ilse et al., *Joule* 3 (2019) · El Morshedy & Elbanhawy, *Discover Energy* 6 (2026) ·
Di Biagio et al., *ACP* 19 (2019) · Ohno, *Opt. Eng.* 44 (2005) · Widrow & Kollár, *Quantization Noise* (2008) ·
TI ADS111x datasheet SBAS444E · Holmgren et al., pvlib, *JOSS* 3 (2018) · IEC 61724-1:2021.
""")
