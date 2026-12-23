import numpy as np
import scipy as sp
import scipy.integrate
import scipy.interpolate

#def interp_1d_log_space(x, y):
 #   return sp.interpolate.interp1d(np.log10(x), y, kind='quadratic', bounds_error=False, fill_value='extrapolate')

def integrate_log_space(x, y, a, b):
    interp = sp.interpolate.interp1d(np.log10(x), y, kind='quadratic', fill_value='extrapolate')
    def integrand(log_x):
        return interp(log_x) * np.log(10) * 10**log_x
    return sp.integrate.quad(integrand, np.log10(a), np.log10(b), limit=10000)

class get_data_from_Murase():
    
    def __init__(self, filename):
        block_data = []
        with open(filename, "r") as f:
            block = []
            for line in f:
                if line.strip():
                    block.append([float(x) for x in line.strip().split()])
                elif block:
                    block_data.append(np.array(block))
                    block = []
            if block:
                block_data.append(np.array(block))
                
        self.dN_dE_CR = np.array([[row[7] * row[13] * 1e9 for row in block] for block in block_data])
        self.energy_vals = np.array([row[0] / 1e9 for row in block_data[0]]) # convert eV -> GeV
        
        if "/IIn/" in filename or "II-PD1_0Rw1e15" in filename:
            self.times = [1e5 * 10**(0.1 * k) for k in range(len(self.dN_dE_CR))]
        else:
            self.times = [1e3 * 10**(0.1 * k) for k in range(len(self.dN_dE_CR))]
            
    def time_integral_dN_dE(self):
        time_integrated_dN_dE = np.zeros(384)
        dN_dE_tot = self.dN_dE_CR

        for e in range(384):
            dN_dE = dN_dE_tot [:, e]
            integral = integrate_log_space(self.times, dN_dE, self.times[0], self.times[-1])[0]
            #print(dN_dE)
            #print(integral)
            time_integrated_dN_dE[e] = integral
        return time_integrated_dN_dE

import numpy as np
import scipy as sp
import scipy.integrate
import scipy.interpolate

##################################################
# Utilities
##################################################

def integrate_log_space(x, y, a, b):
    interp = sp.interpolate.interp1d(np.log10(x), y, kind='quadratic', fill_value='extrapolate')
    def integrand(log_x):
        return interp(log_x) * np.log(10) * 10**log_x
    return sp.integrate.quad(integrand, np.log10(a), np.log10(b), limit=10000)


##################################################
# Murase data loader
##################################################

class get_data_from_Murase():
    
    def __init__(self, filename):
        block_data = []
        with open(filename, "r") as f:
            block = []
            for line in f:
                if line.strip():
                    block.append([float(x) for x in line.strip().split()])
                elif block:
                    block_data.append(np.array(block))
                    block = []
            if block:
                block_data.append(np.array(block))
                
        self.dN_dE_CR = np.array([[row[7] * row[13] * 1e9 for row in block] for block in block_data])
        self.energy_vals = np.array([row[0] / 1e9 for row in block_data[0]])
        
        if "/IIn/" in filename or "II-PD1_0Rw1e15" in filename:
            self.times = [1e5 * 10**(0.1 * k) for k in range(len(self.dN_dE_CR))]
        else:
            self.times = [1e3 * 10**(0.1 * k) for k in range(len(self.dN_dE_CR))]
            
    def time_integral_dN_dE(self):
        time_integrated_dN_dE = np.zeros(len(self.energy_vals))
        dN_dE_tot = self.dN_dE_CR

        for e in range(len(self.energy_vals)):
            dN_dE = dN_dE_tot[:, e]
            integral = integrate_log_space(self.times, dN_dE, self.times[0], self.times[-1])[0]
            time_integrated_dN_dE[e] = integral
        return time_integrated_dN_dE


##################################################
# Cross sections (MUST come before detector class)
##################################################

class make_cs():
    
    def __init__(self):
        self.nu_mu_cs_cc_n = np.loadtxt("cs_files/nu_mu_H2_cc_n.txt", dtype=float)
        self.nu_mu_cs_cc_p = np.loadtxt("cs_files/nu_mu_H2_cc_p.txt", dtype=float)
        self.nu_mu_bar_cs_cc_n = np.loadtxt("cs_files/nu_mu_bar_H2_cc_n.txt", dtype=float)
        self.nu_mu_bar_cs_cc_p = np.loadtxt("cs_files/nu_mu_bar_H2_cc_p.txt", dtype=float)
        
    def get_nu_mu_cs_cc_avg(self, energy):
        cs_p = np.interp(energy, self.nu_mu_cs_cc_p[:,0], self.nu_mu_cs_cc_p[:,1]*1e-38)
        cs_n = np.interp(energy, self.nu_mu_cs_cc_n[:,0], self.nu_mu_cs_cc_n[:,1]*1e-38)
        return 0.5*(cs_p + cs_n)

    def get_nu_mu_bar_cs_cc_avg(self, energy):
        cs_p = np.interp(energy, self.nu_mu_bar_cs_cc_p[:,0], self.nu_mu_bar_cs_cc_p[:,1]*1e-38)
        cs_n = np.interp(energy, self.nu_mu_bar_cs_cc_n[:,0], self.nu_mu_bar_cs_cc_n[:,1]*1e-38)
        return 0.5*(cs_p + cs_n)


##################################################
# Detector + source properties
##################################################

class get_det_mass:
    def __init__(self, det_mass):
        self.det_mass = det_mass

class get_SN_dist:
    def __init__(self, dist):
        self.dist = dist


##################################################
# Binned detector class (FIXED)
##################################################

class detect_SNe_nu_binned(get_det_mass, get_SN_dist, get_data_from_Murase, make_cs):
    
    def __init__(self, det_mass, dist, filename, cross_section='cc'):
        get_det_mass.__init__(self, det_mass)
        get_SN_dist.__init__(self, dist)
        get_data_from_Murase.__init__(self, filename)
        make_cs.__init__(self)
        self.cs = cross_section
        self._time_integrated_dN_dE = self.time_integral_dN_dE()
        
    def num_nucleons_DUNE(self):
        tons = self.det_mass
        g = tons * 1e6
        mol = g / 55.845
        atoms = mol * 6.02e23
        return atoms * 56
    
    def sphere_area(self):
        radius_cm = self.dist * 3.086e21
        return 4 * np.pi * radius_cm**2
    
    def get_energy_integrand_dN(self, energy):
        interp = np.interp(np.log10(energy), np.log10(self.energy_vals), self._time_integrated_dN_dE)
        return interp * self.get_nu_mu_cs_cc_avg(energy) * self.num_nucleons_DUNE() / self.sphere_area()

    def get_energy_integrand_dN_bar(self, energy):
        interp = np.interp(np.log10(energy), np.log10(self.energy_vals), self._time_integrated_dN_dE)
        return interp * self.get_nu_mu_bar_cs_cc_avg(energy) * self.num_nucleons_DUNE() / self.sphere_area()

    def get_starting_events(self, energy_range):
        x = np.logspace(np.log10(100), np.log10(1e7), 1000)
        y = self.get_energy_integrand_dN(x)
        y_bar = self.get_energy_integrand_dN_bar(x)

        nu = integrate_log_space(x, y/2, energy_range[0], energy_range[-1])[0]
        nu_bar = integrate_log_space(x, y_bar/2, energy_range[0], energy_range[-1])[0]

        return nu + nu_bar

    def get_starting_events_binned(self, energy_edges):
        energy_edges = np.asarray(energy_edges, dtype=float)
        nE = len(energy_edges) - 1

        x = np.logspace(np.log10(100), np.log10(1e7), 1000)
        y = self.get_energy_integrand_dN(x)
        y_bar = self.get_energy_integrand_dN_bar(x)

        events_E = np.zeros(nE)

        for i in range(nE):
            e_low = energy_edges[i]
            e_high = energy_edges[i+1]

            nu_bin = integrate_log_space(x, y/2, e_low, e_high)[0]
            nu_bar_bin = integrate_log_space(x, y_bar/2, e_low, e_high)[0]

            events_E[i] = nu_bin + nu_bar_bin

        return events_E


class make_cs():
    
    def __init__(self):
        self.nu_mu_cs_cc_n = np.loadtxt("cs_files/nu_mu_H2_cc_n.txt", dtype=float)
        self.nu_mu_cs_cc_p = np.loadtxt("cs_files/nu_mu_H2_cc_p.txt", dtype=float)
        self.nu_mu_bar_cs_cc_n = np.loadtxt("cs_files/nu_mu_bar_H2_cc_n.txt", dtype=float)
        self.nu_mu_bar_cs_cc_p = np.loadtxt("cs_files/nu_mu_bar_H2_cc_p.txt", dtype=float)
        
    def get_nu_mu_cs_cc_n(self, energy):
        return np.interp(energy, self.nu_mu_cs_cc_n[:, 0], self.nu_mu_cs_cc_n[:, 1] * 1e-38)
    
    def get_nu_mu_cs_cc_p(self, energy):
        return np.interp(energy, self.nu_mu_cs_cc_p[:, 0], self.nu_mu_cs_cc_p[:, 1] * 1e-38)
    
    def get_nu_mu_bar_cs_cc_n(self, energy):
        return np.interp(energy, self.nu_mu_bar_cs_cc_n[:, 0], self.nu_mu_bar_cs_cc_n[:, 1] * 1e-38)
    
    def get_nu_mu_bar_cs_cc_p(self, energy):
        return np.interp(energy, self.nu_mu_bar_cs_cc_p[:, 0], self.nu_mu_bar_cs_cc_p[:, 1] * 1e-38)
    
    def get_nu_mu_cs_cc_avg(self, energy):
    
        cs_p = np.interp(energy, self.nu_mu_cs_cc_p[:,0], self.nu_mu_cs_cc_p[:,1]*1e-38)
        cs_n = np.interp(energy, self.nu_mu_cs_cc_n[:,0], self.nu_mu_cs_cc_n[:,1]*1e-38)
        avg = 0.5*(cs_p+cs_n)
        return 0.5*(cs_p+cs_n)
        #print(0.5 * (get_nu_mu_cs_cc_n(energy) + get_nu_mu_cs_cc_p(energy)))
        #return 0.5 * (get_nu_mu_cs_cc_n(energy) + get_nu_mu_cs_cc_p(energy))

    def get_nu_mu_bar_cs_cc_avg(self, energy):
        #return 0.5 * (get_nu_mu_bar_cs_cc_n(energy) + get_nu_mu_bar_cs_cc_p(energy))
        cs_bar_p = np.interp(energy, self.nu_mu_bar_cs_cc_p[:,0], self.nu_mu_bar_cs_cc_p[:,1]*1e-38)
        cs_bar_n = np.interp(energy, self.nu_mu_bar_cs_cc_n[:,0], self.nu_mu_bar_cs_cc_n[:,1]*1e-38)
        avg = 0.5*(cs_bar_p+cs_bar_n)
        return 0.5*(cs_bar_p+cs_bar_n)
    
class get_det_mass:
    def __init__(self, det_mass):
        self.det_mass = det_mass

class get_SN_dist:
    def __init__(self, dist):
        self.dist = dist
        
class detect_SNe_nu(get_det_mass, get_SN_dist, get_data_from_Murase, make_cs):
    
    def __init__(self, det_mass, dist, filename, cross_section='cc'):
        get_det_mass.__init__(self, det_mass)
        get_SN_dist.__init__(self, dist)
        get_data_from_Murase.__init__(self, filename)
        make_cs.__init__(self)
        self.cs = cross_section
        self.nu_mu_cs_interp = self.get_nu_mu_cs_cc_avg
        self.nu_mu_bar_cs_interp = self.get_nu_mu_bar_cs_cc_avg
        self._time_integrated_dN_dE = self.time_integral_dN_dE()
        
    def num_nucleons_DUNE(self):
        tons = self.det_mass
        kg = tons * 1000
        g = kg * 1000
        mol = g / 55.845
        atoms = mol * 6.02e23
        N_det = atoms * 56
        return N_det
    
    def sphere_area(self):
        radius_kpc = self.dist
        radius_cm = radius_kpc * 3.086e21
        area = 4 * np.pi * radius_cm**2
        return area
    
    def get_energy_integrand_dN(self, energy):
        interp_time_integral = np.interp(np.log10(energy), np.log10(self.energy_vals), self._time_integrated_dN_dE)
        #print(_time_integrated_dN_dE)
        #print(interp_time_integral)
        dN = interp_time_integral * self.get_nu_mu_cs_cc_avg(energy) * self.num_nucleons_DUNE() / self.sphere_area()
        #print(interp_time_integral)
        #print(get_nu_mu_cs_cc_avg(energy))
        #print(dN / 2)
        interp_time_integral = np.interp(np.log10(energy), np.log10(self.energy_vals), self._time_integrated_dN_dE)
        #print(0.5*(dN + dN_bar))
        #print(dN_bar / 2)
        return dN

    def get_energy_integrand_dN_bar(self, energy):
        interp_time_integral = np.interp(np.log10(energy), np.log10(self.energy_vals), self._time_integrated_dN_dE)
        dN_bar = interp_time_integral * self.get_nu_mu_bar_cs_cc_avg(energy) * self.num_nucleons_DUNE() / self.sphere_area()
        #print(dN_bar / 2)
        return dN_bar
        
    def get_starting_events(self, energy_range):
        x = np.logspace(np.log10(100), np.log10(1e7), 1000)
        y = self.get_energy_integrand_dN(x)
        y_bar = self.get_energy_integrand_dN_bar(x)

        #print(y / 2)
        #print(y_bar / 2)
    
        nu_events = integrate_log_space(x, y / 2, energy_range[0], energy_range[-1])[0]
        nu_bar_events = integrate_log_space(x, y_bar / 2, energy_range[0], energy_range[-1])[0]
        return nu_events + nu_bar_events

class make_stat_test:

    def __init__(self, signal_array, bkg_array):
        assert len(signal_array) == len(bkg_array), "signal and background must be same size arrays"
        self.signal_array = np.asarray(signal_array, dtype=float)
        self.bkg_array = np.asarray(bkg_array, dtype=float)

    def get_p_value(self):
        q0 = 0.0

        for s, b in zip(self.signal_array, self.bkg_array):
            pois = sp.stats.poisson(mu=s + b)
            N = pois.median()
            Y = b

            if Y <= 0:
                if N == 0:
                    term = 0.0
                else:
                    term = np.inf
            else:
                if N != 0:
                    term = Y - N + N * np.log(N / Y)
                else:
                    term = Y

            q0 += 2 * term

        pval = 0.5 * (1 - sp.special.erf(np.sqrt(q0 / 2)))
        return pval

    def get_test_statistic(self):
        q0 = 0.0

        for s, b in zip(self.signal_array, self.bkg_array):
            pois = sp.stats.poisson(mu=s + b)
            N = pois.median()
            Y = b

            if Y <= 0:
                if N == 0:
                    term = 0.0
                else:
                    term = np.inf
            else:
                if N != 0:
                    term = Y - N + N * np.log(N / Y)
                else:
                    term = Y

            q0 += 2 * term

        return q0


class make_stat_test_flavor_comparison:

    def __init__(self, signal_array, null_array):
        assert len(signal_array) == len(null_array), "signal and null must be same size arrays"
        self.signal_array = np.asarray(signal_array, dtype=float)
        self.null_array = np.asarray(null_array, dtype=float)

    def get_p_value(self):
        q0 = self.get_test_statistic()
        if not np.isfinite(q0):
            return np.nan
        return 0.5 * (1 - sp.special.erf(np.sqrt(q0 / 2)))

    def get_test_statistic(self):
        q0 = 0.0

        eps = 1e-300

        for s, b in zip(self.signal_array, self.null_array):
            N = float(s)
            Y = float(b)

            if not np.isfinite(N) or not np.isfinite(Y):
                return np.nan

            # Clip tiny negative numerical noise
            if N < 0 and abs(N) < 1e-12:
                N = 0.0
            if Y < 0 and abs(Y) < 1e-12:
                Y = 0.0

            if N < 0 or Y < 0:
                return np.nan

            if Y == 0.0:
                if N == 0.0:
                    term = 0.0
                else:
                    return np.nan
            else:
                if N == 0.0:
                    term = Y
                else:
                    ratio = N / Y
                    if ratio <= 0 or not np.isfinite(ratio):
                        return np.nan
                    term = Y - N + N * np.log(max(ratio, eps))

            if not np.isfinite(term):
                return np.nan

            q0 += 2.0 * term

        return q0