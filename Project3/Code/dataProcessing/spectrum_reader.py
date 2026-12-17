import numpy as np
import numpy.typing as npt
from uncertainties import ufloat, unumpy


import matplotlib.pyplot as plt
import scipy.optimize as so
import scipy.stats as ss
import scipy.integrate as si
import scipy.signal as ssign
from dataclasses import dataclass
from typing import Optional, Tuple, List


def pol1( x: npt.ArrayLike, a: float, b: float):
    x_array: np.ndarray = np.asarray(x)
    return a * x_array + b
    
def pol1_err( x: npt.ArrayLike, a_err: float, b_err: float):
    x_array: np.ndarray = np.asarray(x)
    return np.sqrt( np.power(x_array * a_err, 2) + b_err * b_err)

def inv_pol1( x: npt.ArrayLike, a: float, b: float):
    x_array: np.ndarray = np.asarray(x)
    return (x_array - b) / a


def pol2(x: npt.ArrayLike, a: float, b:float, c:float):
    x_array: np.ndarray = np.asarray(x)
    return a*x_array**2 + b * x_array + c

def pol2_err(x: npt.ArrayLike, a_err: float, b_err: float, c_err: float):
    x_array: np.ndarray = np.asarray(x)
    return np.sqrt(
        np.power(x_array**2 * a_err, 2) +  # Error contribution from 'a'
        np.power(x_array * b_err, 2) +    # Error contribution from 'b'
        c_err**2                           # Error contribution from 'c'
    )

def inv_pol2(y: npt.ArrayLike, a: float, b: float, c: float):
    y_array: np.ndarray = np.asarray(y)
    discriminant = b**2 - 4 * a * (c - y_array)
    
    # Ensure we have real solutions (discriminant should be non-negative)
    if np.any(discriminant < 0):
        raise ValueError("No real solutions for given y values.")
    
    root1 = (-b + np.sqrt(discriminant)) / (2 * a)  # First root
    root2 = (-b - np.sqrt(discriminant)) / (2 * a)  # Second root
    return root1, root2  # Return both roots


def gaus( x: npt.ArrayLike, k, mu, sigma) -> np.ndarray:
    x_array: np.ndarray = np.asarray(x, dtype=np.float64)

    return k * np.exp( -0.5 * np.power( (x_array - mu) / sigma, 2) )

def exp_gaus( x: npt.ArrayLike, A, lam, k, mu, sigma) -> np.ndarray:
    x_array: np.ndarray = np.asarray(x, dtype=np.float64)

    return A * np.exp(-lam * x_array) + k * np.exp( -0.5 * np.power( (x_array - mu) / sigma, 2) )

def exp_2gaus( x: npt.ArrayLike, A, lam, k1, mu1, sigma1, k2, mu2, sigma2) -> np.ndarray:
    x_array: np.ndarray = np.asarray(x, dtype=np.float64)

    return A * np.exp(-lam * x_array) + k1 * np.exp( -0.5 * np.power( (x_array - mu1) / sigma1, 2) ) + k2 * np.exp( -0.5 * np.power( (x_array - mu2) / sigma2, 2) )

def exp_3gaus( x: npt.ArrayLike, A, lam, k1, mu1, sigma1, k2, mu2, sigma2, k3, mu3, sigma3, ) -> np.ndarray:
    x_array: np.ndarray = np.asarray(x, dtype=np.float64)

    return A * np.exp(-lam * x_array) + k1 * np.exp( -0.5 * np.power( (x_array - mu1) / sigma1, 2) ) \
        + k2 * np.exp( -0.5 * np.power( (x_array - mu2) / sigma2, 2) ) + k3 * np.exp( -0.5 * np.power( (x_array - mu3) / sigma3, 2) )



def exp_skewnorm(x, A, lam, height, mu, FWHM ,skewness):
    """
    Params:
        A : Amplitude of exp
        lam : exp coeff

        height : amplitude parameter. Corresponds to height in data
        mu : mean location parameter
        FWHM : width
        a : skewness parameter

    """
    x_array: np.ndarray = np.asarray(x, dtype=np.float64)

    
    sigma = FWHM / 2.355
    k = height * sigma * np.sqrt(np.pi)

    return  A * np.exp(-lam * x_array) + k * ss.skewnorm.pdf(x_array, loc=mu, scale=sigma, a=skewness)
def pol2_skewgauss(x: npt.ArrayLike, a: float, b: float, c: float, k: float, mu: float, sigma: float, skew: float) -> np.ndarray:
    x_array: np.ndarray = np.asarray(x)

    return a * np.power(x_array, 2) + b * x_array + c + ss.skewnorm.pdf(x_array, skew, mu, sigma) * k


def pol2_skewgauss_gaus(x: npt.ArrayLike, a: float, b: float, c: float, k: float, mu: float, sigma: float, skew: float,  k_gaus : float, mu_gaus : float, sigma_gaus : float,) -> np.ndarray:
    x_array: np.ndarray = np.asarray(x)

    return a * np.power(x_array, 2) + b * x_array + c + ss.skewnorm.pdf(x_array, skew, mu, sigma) * k + k_gaus * np.exp( -0.5 * np.power( (x_array - mu_gaus) / sigma_gaus, 2) )

def pol2_skewgauss_2gaus(x: npt.ArrayLike, a: float, b: float, c: float, k: float, mu: float, sigma: float, skew: float,  k_gaus : float, mu_gaus : float, sigma_gaus : float, k2_gaus : float, mu2_gaus : float, sigma2_gaus : float,) -> np.ndarray:
    x_array: np.ndarray = np.asarray(x)

    return a * np.power(x_array, 2) + b * x_array + c + ss.skewnorm.pdf(x_array, skew, mu, sigma) * k + k_gaus * np.exp( -0.5 * np.power( (x_array - mu_gaus) / sigma_gaus, 2) ) + k2_gaus * np.exp( -0.5 * np.power( (x_array - mu2_gaus) / sigma2_gaus, 2) )

def skewgauss(x: npt.ArrayLike, k: float, mu: float, sigma: float, skew: float) -> np.ndarray:
    x_array: np.ndarray = np.asarray(x)

    return ss.skewnorm.pdf(x_array, skew, mu, sigma) * k


def skewgauss_gaus(x: npt.ArrayLike, k: float, mu: float, sigma: float, skew: float,  k_gaus : float, mu_gaus : float, sigma_gaus : float,) -> np.ndarray:
    x_array: np.ndarray = np.asarray(x)

    return  ss.skewnorm.pdf(x_array, skew, mu, sigma) * k + k_gaus * np.exp( -0.5 * np.power( (x_array - mu_gaus) / sigma_gaus, 2) )

def skewgauss_2gaus(x: npt.ArrayLike, k: float, mu: float, sigma: float, skew: float,  k_gaus : float, mu_gaus : float, sigma_gaus : float, k2_gaus : float, mu2_gaus : float, sigma2_gaus : float,) -> np.ndarray:
    x_array: np.ndarray = np.asarray(x)

    return ss.skewnorm.pdf(x_array, skew, mu, sigma) * k + k_gaus * np.exp( -0.5 * np.power( (x_array - mu_gaus) / sigma_gaus, 2) ) + k2_gaus * np.exp( -0.5 * np.power( (x_array - mu2_gaus) / sigma2_gaus, 2) )

def skewgauss_mode(mu: npt.ArrayLike, sigma: npt.ArrayLike, skew: npt.ArrayLike) -> npt.ArrayLike:
    delta: npt.ArrayLike = skew / np.sqrt(1 + skew * skew)

    return mu + sigma * (np.sqrt(2 / np.pi) * delta - (1 - np.pi / 4) * np.power(np.sqrt(2 / np.pi) * delta, 3) / (1 - 2 / np.pi * delta * delta) - 0.5 * np.exp(- 2 * np.pi/skew))


@dataclass
class PeakResult:
    p : np.ndarray
    p_opt: np.ndarray
    p_err: np.ndarray
    fit_x: np.ndarray
    fit_y: np.ndarray
    bin_centers: np.ndarray
    fit_spec: np.ndarray
    fit_spec_err: np.ndarray
    fit_nbins : np.ndarray 
    chi2: float
    dof: int
    P: float
    spec_bs: np.ndarray
    spec_bs_err: np.ndarray
    fit_range: Tuple[int, int]
    file_path: Optional[str] = None
    label: Optional[str] = None
    meas_time_spec : Optional[int] = None
    fit_y_upper : Optional[np.ndarray] = None
    fit_y_lower : Optional[np.ndarray] = None
    FWHM : Optional[float] = None
    FWHM_err : Optional[float] = None
    resolution : Optional[float] = None
    resolution_err : Optional[float] = None

    def as_dict(self) -> dict:
        return {
            "p_opt": self.p_opt,
            "p_err": self.p_err,
            "fit_curve_x": self.fit_x,
            "fit_curve_y": self.fit_y,
            "bin_centers": self.bin_centers,
            "fit_spec": self.fit_spec,
            "fit_spec_err": self.fit_spec_err,
            "chi2": self.chi2,
            "dof": self.dof,
            "P": self.P,
            "spec_bs": self.spec_bs,
            "spec_bs_err": self.spec_bs_err,
            "fit_range": self.fit_range,
            "file_path": self.file_path,
            "label": self.label
        }
    

    def intrinsic_efficiency(self, abs_intensity, half_life, init_activity, time_passed_since_int_measurement, meas_time, source_detector_distance, detector_distance_err, detector_radius):
        """
        Takes in parameters about measurement and source and outputs total peak efficiency of energy peak

        Parameters:
            - abs_intensity: Absolute intensity of source 
            - half_life : half-life of source
            - init_activity : initial activity on date of production
            - time_passed_since_int_measurement : time passed since initial measurement in same units as half-life
            - meas_time : measured time in spectrum
        
        """
        if len(abs_intensity) == 1:
            self.N_counts_in_fit_mean = int(np.trapezoid(self.fit_y, self.fit_x)) #finds counts by integrating under fit. Will lead to
            self.N_counts_in_fit_upper = int(np.trapezoid(self.fit_y_upper, self.fit_x))
            self.N_counts_in_fit_lower = int(np.trapezoid(self.fit_y_lower, self.fit_x))
        if len(abs_intensity) == 2:
            self.N_counts_in_fit_mean = np.zeros(2)
            self.N_counts_in_fit_upper = np.zeros(2)
            self.N_counts_in_fit_lower = np.zeros(2)


            minima_indexes_fit_y = ssign.argrelextrema(self.fit_y, np.less)[0][0]
            start, end = 0, self.fit_y.size
            middle = minima_indexes_fit_y
            ranges = [slice(start, middle), slice(middle, end)]

            minima_indexes_fit_y_upper = ssign.argrelextrema(self.fit_y_upper, np.less)[0][0]
            start, end = 0, self.fit_y_upper.size
            middle = minima_indexes_fit_y_upper
            ranges_upper = [slice(start, middle), slice(middle, end)]

            minima_indexes_fit_y_lower = ssign.argrelextrema(self.fit_y_lower, np.less)[0][0]
            start, end = 0, self.fit_y_lower.size
            middle = minima_indexes_fit_y_lower
            ranges_lower = [slice(start, middle), slice(middle, end)]

            for i in range(len(abs_intensity)):
                self.N_counts_in_fit_mean[i] = int(np.trapezoid(self.fit_y[ranges[i]], self.fit_x[ranges[i]])) #finds counts by integrating under fit. Will lead to
                self.N_counts_in_fit_upper[i] = int(np.trapezoid(self.fit_y_upper[ranges_upper[i]], self.fit_x[ranges_upper[i]]))
                self.N_counts_in_fit_lower[i] = int(np.trapezoid(self.fit_y_lower[ranges_lower[i]], self.fit_x[ranges_lower[i]]))

        self.sigma_N_counts = (self.N_counts_in_fit_upper - self.N_counts_in_fit_lower)/2
        activity = init_activity * np.exp(-time_passed_since_int_measurement*(np.log(2)/half_life)) #activity of source after time
     
        # print(f"{init_activity*1e-6 = }")

        self.tot_peak_eff = self.N_counts_in_fit_mean/(activity * meas_time * abs_intensity) 
        self.sigma_tot_peak_eff = np.sqrt((1/(activity * meas_time * abs_intensity))**2 * self.sigma_N_counts**2)

        print(f"---------->  Peak efficiencies for {self.label}")
        print(f"-----> Total peak efficiency: {self.tot_peak_eff} +- {self.sigma_tot_peak_eff}")
        print(f"     Absolute intensity: {abs_intensity}")
        print(f"     Measured time: {meas_time}")
        print(f"     Counts under fit: {self.N_counts_in_fit_mean} +- {self.sigma_N_counts}")
        print(f"     Activity at current time: {activity*1e-6:0.4f} MBq")

    
        # calculating solid angle
        d = source_detector_distance
        self.solid_angle = 2*np.pi * (1 - (d)* (d**2 + detector_radius**2)**(-1/2))
        
        #error propagation
        d_solid_angle_d_d = 2 * np.pi *  (d**2 * (d**2 + detector_radius**2)**(-3/2) - (d**2 + detector_radius**2)**(-1/2))
        d_solid_angle_d_a = -(-d*detector_radius*(d**2+ detector_radius**2)**(-3/2))

        # print(f"{d_solid_angle_d_d= }, {d_solid_angle_d_a =}")
        self.sigma_solid_angle = np.sqrt(d_solid_angle_d_d**2 * detector_distance_err**2 + d_solid_angle_d_a**2 *0.0001**2)

        print(f"\n-----> Solid angle for {self.label}")
        print(f"     Distance between detector and source: {source_detector_distance}")
        print(f"     Radius of detector: {detector_radius}")
        print(f"     Solid angle : {self.solid_angle:0.5f} +- {self.sigma_solid_angle:0.5f}\n")
        
        #calculating intrinsic efficiency
        self.intrinsic_eff =  (4*np.pi/self.solid_angle) * self.tot_peak_eff
        # https://en.wikipedia.org/wiki/Propagation_of_uncertainty for f = A/B

        self.sigma_intrinsic_eff = np.abs(self.intrinsic_eff) * np.sqrt((self.sigma_solid_angle/self.solid_angle)**2 + (self.sigma_tot_peak_eff/self.tot_peak_eff)**2)
    
        print(f"-----> Intrinsic efficiency: {self.intrinsic_eff} +- {self.sigma_intrinsic_eff}\n")

        result = {
            "tot_peak_eff" :self.tot_peak_eff,
            "sigma_tot_peak_eff" : self.sigma_tot_peak_eff,
            "solid_angle" : self.solid_angle,
            "sigma_solid_angle" : self.sigma_solid_angle,
            "intrinsic_eff" : self.intrinsic_eff,
            "sigma_intrinsic_eff" : self.sigma_intrinsic_eff
        }
        return result

class Spectrum():
    def __init__(self, background_file_path:str, file_path: str):
        """
        Filepaths to be read are defined. file_path and background_file_path can be the same, but are defined separately
        to distinguish them 

        Parameters:
            file_path : file path of file to be calibrated and such
            background_file_path : filepath that contains background

        """
        self.file_path = file_path
        self.background_file_path = background_file_path
        

    def read_spectrum(self, file_path) -> np.ndarray:
        result: list = []
        with open(file_path) as f:
            npoints: int = 0
            i: int = 0
            at_data: bool = False

            for l in f:
                if not at_data and "$DATA" in l:
                    at_data = True
                    continue
                elif not at_data:
                    continue

                if at_data and npoints == 0:
                    ls: list[str] = l.split()
                    npoints = int(ls[1])
                    continue

                result.append(float(l))
                i += 1

                if i > npoints:
                    break

        return np.asarray(result)
     
    def read_measurement_time(self) -> int:
        with open(self.file_path) as f:
            at_meas_tim: bool = False

            for l in f:
                if not at_meas_tim and "$MEAS_TIM" in l:
                    at_meas_tim = True
                    continue
                elif at_meas_tim:
                    return int(l.split()[0])
                
        return 0

    def set_background(self) -> None:
        """Store background arrays and metadata on this Spectrum for reuse by fits."""
        self.background_spec : np.ndarray = self.read_spectrum(file_path = self.background_file_path)
        self.background_spec_err: np.ndarray = np.sqrt(self.background_spec)
        self.background_meas_time: int = self.read_measurement_time()
        self.background_meas_time_error = 0.5
        self.nbins: int = self.background_spec.size # this is the same for all spectra
        self.bin_low_edges: np.ndarray = np.linspace(0, self.nbins - 1, self.nbins) # this is also the same for all spectra

   


    
    def fit_peak(self, fit_range: tuple[int, int], fit_guess: list[float], fit_name: str, fixed_skewed_gaussian = False, pol2_func = False) -> PeakResult:
        """
        Reads spectrum, takes in prefefined background and subtracts background from spectrum. 
        Then attempts fit dependent on number of parameters resulting in 1-3 fit curves.
        Prints fit parameters and stores all info as an instance of the dataclass PeakResult. 


        Parameters:
        - fit_range: (low, high) channel indices for fitting
        - fit_guess: initial guess list for curve_fit (length 5, 8 or 11)
        - fit_name :
        - fixed_skewed_gaussian:  fixes values of skewed gaussian so normal gaussian can be fit on top 

        Returns: dict containing p_opt, p_err, fit_curve_x, fit_curve_y, bin_centers, fit_spec, fit_spec_err, chi2, dof, P, spec_bs, spec_err, fit_range, filename
        """
        self.fit_name = fit_name

        # read this spectrum
        spec: np.ndarray = self.read_spectrum(self.file_path)
        spec_err: np.ndarray = np.sqrt(spec)
        meas_time: int = self.read_measurement_time()
        self.meas_time = meas_time

        # background scaling and its error
        background_ratio: float = meas_time / self.background_meas_time
        background_ratio_err: float = self.background_meas_time_error * np.sqrt(
            np.power(1 / self.background_meas_time, 2) + np.power(meas_time / self.background_meas_time**2, 2)
        )

        # background-subtracted spectrum and error propagation
        spec_bs: np.ndarray = spec - self.background_spec * background_ratio
        spec_bs[spec_bs < 0] = 0

        spec_bs_err: np.ndarray = np.sqrt(
            np.power(spec_err, 2)
            + np.power(self.background_spec_err * background_ratio, 2)
            + np.power(self.background_spec * background_ratio_err, 2)
        )

        fit_nbins: int = fit_range[1] - fit_range[0]
        fit_bin_centers: np.ndarray = np.linspace(fit_range[0], fit_range[1] - 1, fit_nbins) + 0.5
        fit_spec: np.ndarray = spec[fit_range[0]: fit_range[1]]
        fit_spec_err: np.ndarray = spec_bs_err[fit_range[0]: fit_range[1]]

        # Remove zero bins for fitting
        nonzero = fit_spec.nonzero()[0]
        fit_bin_centers = fit_bin_centers[nonzero]
        fit_spec = fit_spec[nonzero]
        fit_spec_err = fit_spec_err[nonzero]
        fit_nbins = nonzero.size
        self.fit_nbins = fit_nbins

        print(f"------------- {fit_name} fit output:---------------")

        if fixed_skewed_gaussian == False:
            # Choose fit function based on peak count
            def fit_func(x, *params):
    
                if len(fit_guess) == 3:
                    return gaus(x, *params)
                elif len(fit_guess) == 5:
                    return exp_gaus(x, *params)
                elif len(fit_guess) == 8:
                    return exp_2gaus(x, *params)
                
                elif pol2_func == False:
                    if len(fit_guess) == 4:
                        return skewgauss(x, *params)
                    elif len(fit_guess) == 7:
                        return skewgauss_gaus(x, *params)
                    elif len(fit_guess) == 10:
                        return skewgauss_2gaus(x, *params)
                    
                elif pol2_func == True:
                    if len(fit_guess) == 7:
                        return pol2_skewgauss(x, *params)
                    elif len(fit_guess) == 10:
                        return pol2_skewgauss_gaus(x, *params)
                    elif len(fit_guess) == 11:
                        return exp_3gaus(x, *params)
                else:
                    raise ValueError("Invalid number of parameters for fit function.")
        else:
            # Fixed parameters for the skewed gaussian
            if pol2_func == False:
                k, mu, sigma, skew = fit_guess[:4]
                if len(fit_guess) == 7:
                    def fit_func(x, k_gaus, mu_gaus, sigma_gaus):
                        return skewgauss_gaus(x,k, mu, sigma, skew, k_gaus, mu_gaus, sigma_gaus)
                elif len(fit_guess) == 10:
                    def fit_func(x, k_gaus, mu_gaus, sigma_gaus, k2_gaus, mu2_gaus, sigma2_gaus):
                        return skewgauss_2gaus(x, k, mu, sigma, skew, k_gaus, mu_gaus, sigma_gaus, k2_gaus, mu2_gaus, sigma2_gaus)

            elif pol2_func == True:
                a, b, c, k, mu, sigma, skew = fit_guess[:7]
                if len(fit_guess) == 10:
                    def fit_func(x, k_gaus, mu_gaus, sigma_gaus):
                        return pol2_skewgauss_gaus(x, a, b, c, k, mu, sigma, skew, k_gaus, mu_gaus, sigma_gaus)
                elif len(fit_guess) == 13:
                    def fit_func(x, k_gaus, mu_gaus, sigma_gaus, k2_gaus, mu2_gaus, sigma2_gaus):
                        return pol2_skewgauss_2gaus(x, a, b, c, k, mu, sigma, skew, k_gaus, mu_gaus, sigma_gaus, k2_gaus, mu2_gaus, sigma2_gaus)
        
        try:
            if fixed_skewed_gaussian == False:
                fit_guesses = fit_guess
            elif fixed_skewed_gaussian == True and pol2_func == True:
                fit_guesses = fit_guess[7:len(fit_guess)]
            elif fixed_skewed_gaussian == True and pol2_func == False:
                fit_guesses = fit_guess[4:len(fit_guess)]

            p_opt, p_cov = so.curve_fit(fit_func, fit_bin_centers, fit_spec, fit_guesses, fit_spec_err, absolute_sigma=True)
            p_err: np.ndarray = np.sqrt(np.diag(p_cov))
        except Exception as e:
            print(f"{self.file_path} fit failed: {e}")
            p_opt = np.asarray(fit_guesses)
            p_err = np.zeros_like(p_opt)

        self.p = unumpy.uarray(p_opt,p_err)
        

        fit_curve: np.ndarray = fit_func(fit_bin_centers, *p_opt)
        fit_chi2: float = np.sum(np.power((fit_spec - fit_curve), 2) / fit_curve)
        fit_dof: int = fit_nbins - len(p_opt)
        fit_P: float = float(ss.chi2.sf(fit_chi2, fit_dof))

        fit_x: np.ndarray = np.linspace(fit_range[0], fit_range[1], 1000)
        fit_y: np.ndarray = fit_func(fit_x, *p_opt)

        self.fit_x = fit_x
        self.fit_y = fit_y
        # Print fit results in formatted style
        

        print(f"  chi2: {fit_chi2 : .2f}")
        print(f"  chi2 / dof: {fit_chi2 / fit_dof : .2f}")
        print(f"  P value: {fit_P : 2e}")
        print(f"------ >    Fit parameters:")
        
        for i, (val, err) in enumerate(zip(p_opt, p_err)):
            if fixed_skewed_gaussian == False:
                if len(fit_guess) not in (3,4,7,10):
                    param_names = ["A", "lambda", "k", "mu", "sigma",
                            "k2", "mu2", "sigma2", "k3", "mu3", "sigma3"]
                    
                elif len(fit_guess) == 3:
                    param_names = [
                        "k", "mu", "sigma"]
                    
                elif pol2_func == True:
                    param_names = [
                        "a", "b", "c", "k_skew", "mu_skew", "sigma_skew", "skew", "k_gaus", "mu_gaus", "sigma_gaus"]
                    
                elif pol2_func == False:
                    param_names = [
                         "k_skew", "mu_skew", "sigma_skew", "skew", "k_gaus", "mu_gaus", "sigma_gaus"]
                    
            elif fixed_skewed_gaussian == True:
                param_names = [
                    "k_gaus", "mu_gaus", "sigma_gaus", "k2_gaus", "mu2_gaus", "sigma2_gaus"]

            if i < len(param_names):
                print(f"  {param_names[i]}: {val : .2f} +/- {err : .2f}")
            else:
                print(f"  param{i}: {val : .2f} +/- {err : .2f}")

        print("\n")    



        result = PeakResult(
            p = self.p,
            p_opt=p_opt,
            p_err=p_err,
            fit_x=fit_x,
            fit_y=fit_y,
            bin_centers=fit_bin_centers,
            fit_spec=fit_spec,
            fit_spec_err=fit_spec_err,
            fit_nbins = fit_nbins,
            chi2=fit_chi2,
            dof=fit_dof,
            P=fit_P,
            spec_bs=spec_bs,
            spec_bs_err=spec_bs_err,
            meas_time_spec = meas_time,
            fit_range=fit_range,
            file_path=self.file_path,
            label=fit_name
        )

        return result
    
    def plot_fits(self, output_file_name:str, source_label:str, peak_dataclasses:list, peaks_list_colors:list, peaks_linestyles:list, xlim:tuple = (None,None), ylim:tuple = (None,None), title = None, figsize = (6,5), plot_fits = True, ylog = False, plot_legend = True) :
        """
        Plots the histogram of the spectra that are backgroundremoved with fits.

        Parameters:
            - plot_type : either "channel" number or "energy" plot
            - output_file_name : filename,including extention (.png,.jpg,.pdf)
            - source_label : label corresponding to original source
            - peaks_dicts_list : list containing all dictionaries of the peaks we want to plot our fits for
            - peaks_list_colors : list containing color names for peak plotting
            - peaks_linestyles : list containing linestyles for peak plotting
            - xlim : tuple with xlimits for plotting
            - ylim : --:-- ylims --:--
            - plot_fits: True or False. Handy if you don't want to plot the fits
            - ylog: True or False. Makes ylog plots
        """
        fig, ax = plt.subplots(1, 1, figsize=figsize)

        
        ax.hist(self.bin_low_edges, self.nbins, range=(0, self.nbins), weights=peak_dataclasses[0].spec_bs, histtype="step", label=source_label)
        if plot_fits == True:
            for i in range(len(peak_dataclasses)):
                ax.plot(peak_dataclasses[i].fit_x, peak_dataclasses[i].fit_y, color=peaks_list_colors[i], label=f"{peak_dataclasses[i].label} fit", linestyle = peaks_linestyles[i])
                if plot_legend == True:
                    ax.legend(loc="upper right")
                ax.set_xlabel("Channel number")

        ax.set_ylabel("Counts / channel")
        
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(title)
        if ylog == True:
            ax.set_yscale("log")

        fig.savefig(f"{output_file_name}", dpi=400, bbox_inches="tight")
        plt.close()
        
    

def peak_plotter(figsize):
    """

    Implement plotting utilities here (e.g., multi-peak overlays, residuals).
    For now this is a no-op placeholder to keep the module importable.
    """
    fig,ax = plt.subplots(1,1, figsize = figsize)
    ax.hist()

    pass


class Cal_and_energies():
    def __init__(self, peak_dataclasses, background, energies):
        self.peak_dataclasses = peak_dataclasses
        self.background = background
        self.energies = energies

    def calibration(self, p_opt_list, p_err_list, polynomial_order = "first order"):


        """
        Parameters:
            - p_opt_list : list of p_opt values that have to be picked out
            - p_err_list : --:-- p_err --:--
            - polynomial_order : "first order" or "second order". Polynomial order to do energy fit to
        NOTE: "Second order" doesn't currently work. It needs some fixing on how to handle output as it returns two roots, while cure_fit only takes one
        Wanted values for p_cov_lost and p_opt_list has to be defined by picking out needed values. Example below:

        Example definiton of  calibration_x: np.ndarray = np.asarray([gamma_peak_dict["p_opt"][3],cesium_p_opt[3], cobolt_p_opt[3], cobolt_p_opt[6], background_p_opt[3]], dtype=np.float64)
        calibration_x_err: np.ndarray = np.asarray([gamma_peak_dict["p_err"][3], cesium_p_err[3], cobolt_p_err[3], cobolt_p_err[6], background_p_err[3]], dtype=np.float64)
        """

        if polynomial_order == "first order":
            pol = pol1
            inv_pol = inv_pol1
            pol_err = pol1_err
        elif polynomial_order == "second order":
            pol = pol2
            inv_pol = inv_pol2
            pol_err = pol2_err
            
        
        calibration_x = np.asarray(p_opt_list)
        calibration_x_err = np.asarray(p_err_list)


        calibration_y: np.ndarray = np.asarray(self.energies, dtype=np.float64) # error is small enough to be neglected

        calibration_p_opt: np.ndarray
        calibration_p_cov: np.ndarray

        calibration_p_opt, calibration_p_cov = so.curve_fit(inv_pol, calibration_y, calibration_x, sigma=calibration_x_err, absolute_sigma=True)
        calibration_p_err: np.ndarray = np.sqrt(np.diag(calibration_p_cov))

        calibration_fit: np.ndarray = inv_pol(calibration_y, *calibration_p_opt)

        calibration_fit_chi2: float = np.sum( np.power((calibration_x - calibration_fit) / calibration_x_err, 2) )
        calibration_fit_dof: int = calibration_x.size - 2
        calibration_fit_P: float = float(ss.chi2.sf(calibration_fit_chi2, calibration_fit_dof))
        print("~~~~~~~~~~ Energy calibration fit output: ~~~~~~~~~~")
        print(f"  chi2: {calibration_fit_chi2 : .2f}")
        print(f"  chi2 / dof: {calibration_fit_dof : .2f}")
        print(f"  P value: {calibration_fit_P : 2e}")
        print("Fit parameters:")
        print(f"  a: {calibration_p_opt[0] : .4f} +/- {calibration_p_err[0] : .4f}")
        print(f"  b: {calibration_p_opt[1] : .2f} +/- {calibration_p_err[1] : .2f}")

        calibration_fit_x: np.ndarray = np.linspace(0, self.background.nbins, 1000)
        calibration_fit = pol(calibration_fit_x, *calibration_p_opt)
        calibration_fit_err = pol_err(calibration_fit_x, *calibration_p_err)

    
        # plotting ---
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        ax.errorbar(calibration_x, calibration_y, xerr=calibration_x_err, linestyle="none", marker=".", capsize=5, color="red", label="Data")
        ax.plot(calibration_fit_x, calibration_fit, color="black", label="Fit")
        ax.fill_between(calibration_fit_x, calibration_fit + calibration_fit_err, calibration_fit - calibration_fit_err, color="orange", alpha=0.5, label="Fit error")
        ax.set_ylabel("Energy [keV]")
        ax.set_xlabel("Channel number")
        ax.legend(loc="upper left")

        fig.savefig("calibration.pdf", dpi=400, bbox_inches="tight")
        # ---

        self.cal_bin_width: float = calibration_p_opt[0]
        self.cal_xmin: float = calibration_p_opt[1] + (abs(calibration_p_opt[1] / self.cal_bin_width) + 1) * self.cal_bin_width
        self.cal_xmax: float = float(pol(self.background.nbins, *calibration_p_opt))
        self.cal_nbins = round( (self.cal_xmax - self.cal_xmin) / self.cal_bin_width )

        self.bin_low_edges_cal: np.ndarray = pol(self.background.bin_low_edges, *calibration_p_opt)
        self.nbins = self.background.nbins


    def resolutions(self, spec_bs,spec_bs_err, fit_range:tuple, cal_fit_guess:list, energies:list, peak_names:list, detector_type = None, fano_factor = None, work_needed = None, fixed_skewed_gaussian = False, pol2_func = False) :
        """
        Takes in a spectre, with fit, energ[ies] and peak names and finds resolution

        Parameters: 
            spec_bs : background removed spectre file that is already analysed
            fit_range : range where fit is to be done
            cal_fit_guess: calibration fit guess based on energy
            energies : One or more energies, provided for each peak.
            peak_names : names of peaks
            detector_type: "HPGe" or None. decides how FWHM is calculated
            fixed_skewed_gaussian : True or False. Decides whether or not fit is to be done independent of the skewed gaussian
        
        """


        peak_cal_fit_range: tuple[int, int] = (int((fit_range[0] - self.bin_low_edges_cal[0]) / self.cal_bin_width), int((fit_range[1] - self.bin_low_edges_cal[0]) / self.cal_bin_width))
        peak_cal_fit_bin_centers: np.ndarray = self.bin_low_edges_cal[peak_cal_fit_range[0] : peak_cal_fit_range[1]] + self.cal_bin_width / 2

        peak_cal_fit_spec: np.ndarray = spec_bs[peak_cal_fit_range[0] : peak_cal_fit_range[1]]
        peak_cal_fit_spec_err: np.ndarray = spec_bs_err[peak_cal_fit_range[0]: peak_cal_fit_range[1]]

        peak_cal_fit_spec_nonzero: np.ndarray = peak_cal_fit_spec.nonzero()[0]

        peak_cal_fit_spec = peak_cal_fit_spec[peak_cal_fit_spec_nonzero]
        peak_cal_fit_spec_err = peak_cal_fit_spec_err[peak_cal_fit_spec_nonzero]
        peak_cal_fit_bin_centers = peak_cal_fit_bin_centers[peak_cal_fit_spec_nonzero]
        fit_nbins = peak_cal_fit_spec_nonzero.size

        fit_guess: list[float] = cal_fit_guess


        # Choose fit function based on peak count


        if fixed_skewed_gaussian == False:
            # Choose fit function based on peak count
            def fit_func(x, *params):
    
                if len(fit_guess) == 3:
                    return gaus(x, *params)
                elif len(fit_guess) == 5:
                    return exp_gaus(x, *params)
                elif len(fit_guess) == 8:
                    return exp_2gaus(x, *params)
                
                elif pol2_func == False:
                    if len(fit_guess) == 4:
                        return skewgauss(x, *params)
                    elif len(fit_guess) == 7:
                        return skewgauss_gaus(x, *params)
                    elif len(fit_guess) == 10:
                        return skewgauss_2gaus(x, *params)
                    
                elif pol2_func == True:
                    if len(fit_guess) == 7:
                        return pol2_skewgauss(x, *params)
                    elif len(fit_guess) == 10:
                        return pol2_skewgauss_gaus(x, *params)
                    elif len(fit_guess) == 11:
                        return exp_3gaus(x, *params)
                else:
                    raise ValueError("Invalid number of parameters for fit function.")
        else:
            # Fixed parameters for the skewed gaussian
            if pol2_func == False:
                k, mu, sigma, skew = fit_guess[:4]
                if len(fit_guess) == 7:
                    def fit_func(x, k_gaus, mu_gaus, sigma_gaus):
                        return skewgauss_gaus(x,k, mu, sigma, skew, k_gaus, mu_gaus, sigma_gaus)
                elif len(fit_guess) == 10:
                    def fit_func(x, k_gaus, mu_gaus, sigma_gaus, k2_gaus, mu2_gaus, sigma2_gaus):
                        return skewgauss_2gaus(x, k, mu, sigma, skew, k_gaus, mu_gaus, sigma_gaus, k2_gaus, mu2_gaus, sigma2_gaus)

            elif pol2_func == True:
                a, b, c, k, mu, sigma, skew = fit_guess[:7]
                if len(fit_guess) == 10:
                    def fit_func(x, k_gaus, mu_gaus, sigma_gaus):
                        return pol2_skewgauss_gaus(x, a, b, c, k, mu, sigma, skew, k_gaus, mu_gaus, sigma_gaus)
                elif len(fit_guess) == 13:
                    def fit_func(x, k_gaus, mu_gaus, sigma_gaus, k2_gaus, mu2_gaus, sigma2_gaus):
                        return pol2_skewgauss_2gaus(x, a, b, c, k, mu, sigma, skew, k_gaus, mu_gaus, sigma_gaus, k2_gaus, mu2_gaus, sigma2_gaus)
        
        try:
            if fixed_skewed_gaussian == False:
                fit_guesses = fit_guess
            elif fixed_skewed_gaussian == True and pol2_func == True:
                fit_guesses = fit_guess[7:len(fit_guess)]
            elif fixed_skewed_gaussian == True and pol2_func == False:
                fit_guesses = fit_guess[4:len(fit_guess)]

            peak_cal_p_opt, peak_cal_p_cov = so.curve_fit(fit_func, peak_cal_fit_bin_centers, peak_cal_fit_spec, fit_guesses, peak_cal_fit_spec_err, absolute_sigma=True)
            peak_cal_p_err: np.ndarray = np.sqrt(np.diag(peak_cal_p_cov))
        except Exception as e:
            print(f"{peak_names} fit failed: {e}")
            peak_cal_p_opt = np.asarray(fit_guesses)
            peak_cal_p_err = np.zeros_like(peak_cal_p_opt)


        self.peak_cal_p = unumpy.uarray(peak_cal_p_opt, peak_cal_p_err)
  

        fit_curve: np.ndarray = fit_func(peak_cal_fit_bin_centers, *peak_cal_p_opt)
        fit_chi2: float = np.sum(np.power((peak_cal_fit_spec - fit_curve), 2) / fit_curve)
        fit_dof: int = fit_nbins - len(peak_cal_p_opt)
        fit_P: float = float(ss.chi2.sf(fit_chi2, fit_dof))

        if len(fit_guess) == 3:
            energy = peak_cal_p_opt[1]
            energy_err = peak_cal_p_err[1]
            sigma = peak_cal_p_opt[2]
            sigma_err = peak_cal_p_err[2]
        elif len(fit_guess) == 5:
            energy = peak_cal_p_opt[3]
            energy_err = peak_cal_p_err[3]
            sigma = peak_cal_p_opt[4]
            sigma_err = peak_cal_p_err[4]
        elif len(fit_guess) == 10:
            if fixed_skewed_gaussian == False:
                energy = peak_cal_p_opt[8]
                energy_err = peak_cal_p_err[8]
                sigma = peak_cal_p_opt[9]
                sigma_err = peak_cal_p_err[9]
            else: 
                energy = peak_cal_p_opt[1]
                energy_err = peak_cal_p_err[1]
                sigma = peak_cal_p_opt[2]
                sigma_err = peak_cal_p_err[2]

 
        self.cal_bs_fit_x = np.linspace(peak_cal_fit_bin_centers[0], peak_cal_fit_bin_centers[-1], 1000)

        print(f"\n~~~~~~~~ Energy fit parameters for {peak_names} ~~~~~~~~")
        print(f"  chi2: {fit_chi2 : .2f}")
        print(f"  chi2 / dof: {fit_chi2 / fit_dof : .2f}")
        print(f"  P value: {fit_P : 2e}")
        print(f"------ >    Fit parameters:")
        
        for i, (val, err) in enumerate(zip(peak_cal_p_opt, peak_cal_p_err)):
            if fixed_skewed_gaussian == False:
                if len(fit_guess) != 3 and len(fit_guess) != 7 and len(fit_guess) != 10:
                    param_names = ["A", "lambda", "k", "mu", "sigma",
                            "k2", "mu2", "sigma2", "k3", "mu3", "sigma3"]
                    
                elif len(fit_guess) == 3:
                    param_names = [
                        "k", "mu", "sigma"]
                    
                elif len(fit_guess) == 7 or len(fit_guess) == 10:
                    param_names = [
                        "a", "b", "c", "k_skew", "mu_skew", "sigma_skew", "skew", "k_gaus", "mu_gaus", "sigma_gaus"]
                    
            elif fixed_skewed_gaussian == True:
                param_names = [
                    "k_gaus", "mu_gaus", "sigma_gaus", "k2_gaus", "mu2_gaus", "sigma2_gaus"]
                
            if i < len(param_names):
                print(f"  {param_names[i]}: {val : .2f} +/- {err : .2f}")
            else:
                print(f"  param{i}: {val : .2f} +/- {err : .2f}")


        print("\n") 

        FWHM = "not calculated"
        FWHM_err = "not calculated"
        peak_resolution = "not calculated"
        peak_resolution_err = "not calculated"


        if fixed_skewed_gaussian == False and len(fit_guess) != 7:
            peak_resolution: float = 100 * np.sqrt(8 * np.log(2)) * np.abs(peak_cal_p_opt[2]) /energy
            peak_resolution_err: float = 100 * np.sqrt(8 * np.log(2)) * np.sqrt( np.power(peak_cal_p_err[2] /energy, 2)
                                                    + np.power(peak_cal_p_opt[2] /energy**2 *energy_err, 2))
            FWHM = np.abs(np.sqrt(8 * np.log(2)) *sigma)
            FWHM_err = np.abs(np.sqrt(8 * np.log(2)) *sigma_err)

            print(f" {peak_names[0]} peak resolution ( {energies[0]:.1f} keV):  {peak_resolution : .5f} +/- {peak_resolution_err : .5f}%")
            print(f"            FWHM:  {FWHM : .5f} +/- {FWHM_err : .5f}% keV")


        if len(peak_cal_p_opt) == 8:
            if detector_type == "HPGe":
                peak_resolution = 100* np.sqrt(8 * np.log(2) * fano_factor * work_needed / peak_cal_p_opt[6])
                dE_dp = 100*(8 * np.log(2) * fano_factor * work_needed)**(1/2) * (-1/2)*(peak_cal_p_opt[6])**(-3/2)
                peak_resolution_err = np.abs(dE_dp * peak_cal_p_err[3])
            else:
                peak_resolution: float = 100 * np.sqrt(8 * np.log(2)) * peak_cal_p_opt[4] / peak_cal_p_opt[3]
                peak_resolution_err: float = 100 * np.sqrt(8 * np.log(2)) * np.sqrt( np.power(peak_cal_p_err[7] / peak_cal_p_opt[6], 2)
                                                        + np.power(peak_cal_p_opt[7] / peak_cal_p_opt[6]**2 * peak_cal_p_err[6], 2))
                            
            print(f" {peak_names[1]} peak resolution ( {energies[1]:.1f} keV):  {peak_resolution : .3f} +/- {peak_resolution_err : .3f}%")

        self.cal_bs_fit_y = fit_func(self.cal_bs_fit_x, *peak_cal_p_opt)
        self.fit_y_upper = fit_func(self.cal_bs_fit_x, *(peak_cal_p_opt + peak_cal_p_err))
        self.fit_y_lower = fit_func(self.cal_bs_fit_x, *(peak_cal_p_opt - peak_cal_p_err))
            
        

        
        result = PeakResult(
            p =  self.peak_cal_p,
            p_opt = peak_cal_p_opt,
            p_err = peak_cal_p_err,
            fit_x = self.cal_bs_fit_x,
            fit_y = self.cal_bs_fit_y,
            fit_y_upper = self.fit_y_upper,
            fit_y_lower = self.fit_y_lower,
            bin_centers= peak_cal_fit_bin_centers,
            spec_bs = spec_bs,
            spec_bs_err = spec_bs_err,
            fit_range = fit_range,
            file_path = None,
            fit_spec= peak_cal_fit_spec,
            fit_spec_err= peak_cal_fit_spec_err,
            fit_nbins = fit_nbins,
            chi2=fit_chi2,
            dof=fit_dof,
            P=fit_P,
            label = peak_names,
            FWHM= FWHM,
            FWHM_err= FWHM_err,
            resolution= peak_resolution,
            resolution_err= peak_resolution_err
        )

        return result
    
        
    

    
    

    def plot_energy_fits(self, output_file_name:str, source_label:str, peak_dataclasses:list, peaks_list_colors:list, peaks_linestyles:list, xlim:tuple = (None,None), ylim:tuple = (None,None), title = None, plot_fits = True,figsize = (6,5), several_plot=False, ax = None, fig = None, loc = "upper right", plot_legend = True, plot_beta_centroids = True):
        if several_plot == False:
            fig, ax = plt.subplots(1, 1, figsize=figsize)

        # ax.hist(self.bin_low_edges_cal, self.cal_nbins, range=(0, self.cal_nbins), weights=peak_dataclasses[0].spec_bs, histtype="step", label=source_label)
        cal_bin_width = self.bin_low_edges_cal[1] - self.bin_low_edges_cal[0] if self.bin_low_edges_cal.size > 1 else 1.0
        cal_bin_centers = self.bin_low_edges_cal + cal_bin_width / 2.0
        ax.plot(cal_bin_centers, peak_dataclasses[0].spec_bs, drawstyle="steps-mid", label=source_label)

        if plot_fits == True:
            if plot_beta_centroids == True:
                repeat = range(len(peak_dataclasses))
            elif plot_beta_centroids == False:
                repeat = range(1, len(peak_dataclasses))
                ax.plot(peak_dataclasses[0].fit_x, peak_dataclasses[0].fit_y, color=peaks_list_colors[0], label=f"{peak_dataclasses[0].label[0]} fit", linestyle = peaks_linestyles[0])


            for i in repeat:

                #to plot lines of energy peaks
                p_opt = np.asarray(peak_dataclasses[i].p_opt)
                n_params = p_opt.size
                
                # List of (mu_value, label_text) for this fit
                mus = []
                
   
                if n_params == 3:
                    label = peak_dataclasses[i].label[0] 
                    mus.append(p_opt[1])
                    y_peaks = np.where(peak_dataclasses[i].fit_y == peak_dataclasses[i].fit_y.max())
                    # print(y_peaks)

                elif n_params != 3:
                    y_peaks , prop_dicts = ssign.find_peaks(peak_dataclasses[i].fit_y)
                    # first peak mu at index 3
                    label = peak_dataclasses[i].label[0] 
                    mus.append(p_opt[3])
  
                    if n_params >= 8 and n_params != 10:
                        label = peak_dataclasses[i].label[0] + " and " + (peak_dataclasses[i].label)[1]
                        mus.append(p_opt[6])
                    if n_params >= 11:
                        label =  peak_dataclasses[i].label[0] + " , " + (peak_dataclasses[i].label)[1] +  " and " + (peak_dataclasses[i].label)[2]
                        mus.append(p_opt[9])  

                ax.plot(peak_dataclasses[i].fit_x, peak_dataclasses[i].fit_y, color=peaks_list_colors[i], label=f"{label} fit", linestyle = peaks_linestyles[i])

                for j in range(len(mus)):
                #line for energy cal mu
                    x = np.ones(2) * mus[j]
                    y = np.linspace(0, peak_dataclasses[i].fit_y[y_peaks[j]], 2)
                    ax.text(x[-1] - xlim[1]*0.05 ,y[-1] +  ylim[1]*0.05, s=f"{x[1]:0.2f} KeV", color = "red")
                    ax.plot(x,y, color = "r", linestyle = "dashed")
                        

        ax.set_xlabel("Energy [keV]")
 
    
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
       
        if plot_legend == True:
            ax.legend(loc=loc)
        
        if several_plot == False:
            ax.set_title(title)
            ax.set_ylabel("Counts / Energy")
            fig.savefig(f"{output_file_name}", dpi=400, bbox_inches="tight")
            plt.close()
    


    def plot_energy_fits_several(self, output_file_name:str, source_label:str, peak_dataclasses:list, peaks_list_colors:list, peaks_linestyles:list, xlim:tuple = (None,None), ylim:tuple = (None,None), title = None, plot_fits = True,figsize = (6,5), loc="upper right"):
        fig, ax = plt.subplots(1, 1, figsize=figsize)

        # ax.hist(self.bin_low_edges_cal, self.cal_nbins, range=(0, self.cal_nbins), weights=peak_dataclasses[0].spec_bs, histtype="step", label=source_label)
        cal_bin_width = self.bin_low_edges_cal[1] - self.bin_low_edges_cal[0] if self.bin_low_edges_cal.size > 1 else 1.0
        cal_bin_centers = self.bin_low_edges_cal + cal_bin_width / 2.0
        ax.plot(cal_bin_centers, peak_dataclasses[0].spec_bs, drawstyle="steps-mid", label=source_label)

        if plot_fits != False:
            for i in range(len(peak_dataclasses)):

                #to plot lines of energy peaks
                p_opt = np.asarray(peak_dataclasses[i].p_opt)
                n_params = p_opt.size
                
                # List of (mu_value, label_text) for this fit
                mus = []

                y_peaks , prop_dicts = ssign.find_peaks(peak_dataclasses[i].fit_y)
                x_peaks , prop_dicts = ssign.find_peaks(peak_dataclasses[i].fit_x)

                if n_params >= 5:
                    # first peak mu at index 3
                    label = peak_dataclasses[i].label[0] 
                    mus.append(p_opt[3])
                if n_params >= 8:
                    label = peak_dataclasses[i].label[0] + " and " + (peak_dataclasses[i].label)[1]
                    mus.append(p_opt[6])
                if n_params >= 11:
                    label =  peak_dataclasses[i].label[0] + " , " + (peak_dataclasses[i].label)[1] +  " and " + (peak_dataclasses[i].label)[2]
                    mus.append(p_opt[9])
                    

                ax.plot(peak_dataclasses[i].fit_x, peak_dataclasses[i].fit_y, color=peaks_list_colors[i], label=f"{label} fit", linestyle = peaks_linestyles[i])
                offset = [0.1, 0.15]
                for j in range(len(mus)):
                #line for energy cal mu
                    x = np.ones(2) * mus[j]
                    y = np.linspace(0, peak_dataclasses[i].fit_y[y_peaks[j]], 2)
                    ax.text(x[-1],y[-1] +  np.max(peak_dataclasses[0].spec_bs)*offset[j], s=r"$E_{\gamma}$"+f" = {x[1]:0.2f} KeV", color = "red")
                    ax.plot(x,y, color = "r", linestyle = "dashed")

        ax.set_xlabel("Energy [keV]")
        ax.set_ylabel("Counts / Energy")
    
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(title)
        ax.legend(loc=loc)
        
        fig.savefig(f"{output_file_name}", dpi=400, bbox_inches="tight")
        plt.close()
        return mus