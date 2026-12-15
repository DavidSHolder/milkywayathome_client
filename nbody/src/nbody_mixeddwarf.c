/* Copyright (c) 1993, 2001 Joshua E. Barnes, Honolulu, HI.
     Copyright 2010 Matthew Arsenault, Travis Desell, Boleslaw
Szymanski, Heidi Newberg, Carlos Varela, Malik Magdon-Ismail and
Rensselaer Polytechnic Institute.

Copyright (c) 2016-2018 Siddhartha Shelton
This file is part of Milkway@Home.

Milkyway@Home is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

Milkyway@Home is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.    See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with Milkyway@Home.    If not, see <http://www.gnu.org/licenses/>.

The minimum bracketing method is based on results from "Numerical Recipes,
3rd ed." and conforms to the authors' defintion of intellectual
property under their license, and as such does not conflict with
their copyright to their programs which execute similar algorithms.
*/
#include "nbody_priv.h"
#include "milkyway_util.h"
#include "milkyway_math.h"
#include "milkyway_lua.h"
#include "nbody_lua_types.h"
#include "nbody_dwarf_potential.h"
#include "nbody_mass.h"
#include "nbody_mixeddwarf.h"
#include "nbody_grav.h"
#include "nbody_types.h"
#include "nbody_potential_types.h"
#include "nbody_io.h"
#include "nbody_math_funcs.h"
#include "nbody_king_model.h"
#include "nbody_grav.h"

#if DOUBLEPREC && (defined(__AVX2__) || (defined(__GNUC__) && defined(__x86_64__)))
  #define NB_HAVE_PLUMMER_AVX2 1
  #include <immintrin.h>
  #if defined(__GNUC__) && !defined(__AVX2__)
    #define NB_PLUMMER_AVX2_ENTRY  static __attribute__((noinline, target("avx2,no-fma")))
    #define NB_PLUMMER_AVX2_INLINE static inline __attribute__((always_inline, target("avx2,no-fma")))
  #else
    #define NB_PLUMMER_AVX2_ENTRY  static inline
    #define NB_PLUMMER_AVX2_INLINE static inline
  #endif
  #if defined(__GNUC__) && defined(__x86_64__)
    #define NB_HAVE_PLUMMER_AVX512 1
    #define NB_PLUMMER_AVX512_ENTRY  static __attribute__((noinline, target("avx512f,no-fma")))
    #define NB_PLUMMER_AVX512_INLINE static inline __attribute__((always_inline, target("avx512f,no-fma")))
  #endif
#endif

/*Note: minusfivehalves(x) raises to x^-5/2 power and minushalf(x) is x^-1/2*/

 
/*      MODEL SPECIFIC FUNCTIONS       */
static inline real potential( real r, const Dwarf* comp1, const Dwarf* comp2)
{
    /*Be Careful! this function returns the negative of the potential! this is the value of interest, psi*/
    real potential_light  = get_potential(comp1, r);
    real potential_dark   = get_potential(comp2, r);
    real potential_result = (potential_light + potential_dark);

    return (potential_result);
}

static inline real density( real r, const Dwarf* comp1, const Dwarf* comp2)
{
    /*this is the density distribution function. Returns the density at a given radius.*/

    real density_light = get_density(comp1, r);
    real density_dark  = get_density(comp2, r);
    real density_result = (density_light + density_dark );

    return density_result;
}

static inline real max_finder(real (*profile)(real , real , const Dwarf*, const Dwarf*, mwbool), real r, const Dwarf* comp1, const Dwarf* comp2, mwbool isDark, real a, real b, real c, int limit, real tolerance)
{
    /*this is a maxfinding routine to find the maximum of the density.
     * It uses Golden Section Search as outlined in Numerical Recipes 3rd edition
     */
    const real RATIO = 0.61803399;
    const real RATIO_COMPLEMENT = 1.0 - RATIO;
    int counter = 0;

    real x1 = 0.0, x2 = 0.0;
    real x0 = a;
    real x3 = c;

    if (mw_fabs(b - c) > mw_fabs(b - a))
    {
        x1 = b;
        x2 = b + (RATIO_COMPLEMENT * (c - b)); 
    }
    else
    {
        x2 = b;
        x1 = b - (RATIO_COMPLEMENT * (b - a));
    }

    real profile_x1 = -(*profile)(x1, r, comp1, comp2, isDark);
    real profile_x2 = -(*profile)(x2, r, comp1, comp2, isDark);

    while (mw_fabs(x3 - x0) > (tolerance * (mw_fabs(x1) + mw_fabs(x2)) ) )
    {
        counter++;
        if (profile_x2 < profile_x1)
        {
            x0 = x1;
            x1 = x2;
            x2 = RATIO * x2 + RATIO_COMPLEMENT * x3;
            profile_x1 = (real)profile_x2;
            profile_x2 = -(*profile)(x2, r, comp1, comp2, isDark);
        }
        else
        {
            x3 = x2;
            x2 = x1;
            x1 = RATIO * x1 + RATIO_COMPLEMENT * x0;
            profile_x2 = (real)profile_x1;
            profile_x1 = -(*profile)(x1, r, comp1, comp2, isDark);
        }

        if(counter > limit)
        {
            break;
        }
    }

    if (profile_x1 < profile_x2)
    {
        return (-profile_x1);
    }
    else
    {
        return (-profile_x2);
    }
}


static inline real root_finder(real (*func)(real, const Dwarf*, const Dwarf*), const Dwarf* comp1, const Dwarf* comp2, real function_value, real lower_bound, real upper_bound)
{
    //requires lower_bound and upper_bound to evaluate to opposite sign when func-function_value
    unsigned int i = 0;

    int N = 4;
    unsigned int intervals = N;
    real interval_bound = 0.0;

    /*interval + 1 because for N intervals there are N + 1 values*/
    real values[5];
    real interval_bounds[5];
    /*intervals+1 because you want to include the upperbound in the interval*/
    for(i = 0; i < intervals + 1; i++)
    {
        /* breaking up the range between bounds into smaller intervals*/
        interval_bound = ((upper_bound - lower_bound) * (real)i) / (real)intervals + lower_bound;
        /*function value at those intervals*/
        values[i] = (*func)(interval_bound, comp1, comp2) - function_value;
	if(isnan(values[i]))
	{
		/*If the interval bound is at the singularity, shift it slightly to prevent a nan so that the root can still be found;
		* added specifically to prevent issues with finding the root for an NFW profile*/
		interval_bound += 0.0001;
		values[i] = (*func)(interval_bound, comp1, comp2) - function_value;
	}
	interval_bounds[i] = interval_bound;
    }

    real mid_point = 0;
    real mid_point_funcval = 0;
    unsigned int counter = 0;
    real new_upper_bound = 0;
    real new_lower_bound = 0;
    int roots_found = 0;
    int q = 0;

    /* Find the roots using bisection because it was easy to code and good enough for our purposes
     * this will hop around the different intervals until it checks all of them. This way it does not
     * favor any root.
     */
    for(i = 0; i < intervals; i++)
    {
        q = i;
        if((values[q] > 0 && values[q + 1] < 0) || (values[q] < 0 && values[q + 1] > 0))
        {
            if(values[q] < 0 && values[q + 1] > 0)
            {

                new_lower_bound = interval_bounds[q];
                new_upper_bound = interval_bounds[q + 1];
            }
            else if(values[q] > 0 && values[q + 1] < 0)
            {

                new_lower_bound = interval_bounds[q + 1];
                new_upper_bound = interval_bounds[q];
            }
            else
            {
                continue;
            }

            mid_point_funcval = 1;
            counter = 0;
            while(mw_fabs(mid_point_funcval) > .0001)
            {
                mid_point = (new_lower_bound + new_upper_bound) / 2.0;
                mid_point_funcval = (*func)(mid_point, comp1, comp2) - function_value;

                if(mid_point_funcval < 0.0)
                {
                    new_lower_bound = mid_point;
                }
                else
                {
                    new_upper_bound = mid_point;
                }
                counter++;

                if(counter > 10000)
                {
                    break;
                }
            }

            /* If it found a sign change, then the root finder definitly got close. So it will always say it found one. */
            roots_found++;

        }

        if(roots_found != 0)
        {
            break;
        }
    }

    if(roots_found == 0)
    {
        mid_point = 0.0;
    }

    return mid_point;
}

/*      VELOCITY DISTRIBUTION FUNCTION CALCULATION      */
/* Evaluate 1st & 2nd derivatives and f(x) from a single 5-point stencil (bit-identical to first_derivative + second_derivative). */
static inline void eval_derivs_and_val(real (*func)(const Dwarf*, real), real x, const Dwarf* comp,
                                       real* out_d1, real* out_d2, real* out_f0)
{
    const real h = 0.001;

    if (x >= 2.0 * h)
    {
        real f_m2 = (*func)(comp, (x - 2.0 * h));
        real f_m1 = (*func)(comp, (x - h));
        real f_0  = (*func)(comp, x);
        real f_p1 = (*func)(comp, (x + h));
        real f_p2 = (*func)(comp, (x + 2.0 * h));

        real d1_p1 =   1.0 * f_m2;
        real d1_p2 = - 8.0 * f_m1;
        real d1_p3 = - 1.0 * f_p2;
        real d1_p4 =   8.0 * f_p1;
        *out_d1 = (d1_p1 + d1_p2 + d1_p3 + d1_p4) * inv(12.0 * h);

        real d2_p1 = - 1.0 * f_p2;
        real d2_p2 =  16.0 * f_p1;
        real d2_p3 = -30.0 * f_0;
        real d2_p4 =  16.0 * f_m1;
        real d2_p5 = - 1.0 * f_m2;
        *out_d2 = (d2_p1 + d2_p2 + d2_p3 + d2_p4 + d2_p5) * inv(12.0 * h * h);

        if (out_f0)
            *out_f0 = f_0;
        return;
    }

    /* Forward 5-point stencil near origin (matches first_derivative / second_derivative exactly) */
    real f0 = (*func)(comp, x);
    real f1 = (*func)(comp, x + h);
    real f2 = (*func)(comp, x + 2.0 * h);
    real f3 = (*func)(comp, x + 3.0 * h);
    real f4 = (*func)(comp, x + 4.0 * h);
    *out_d1 = (-25.0 * f0 + 48.0 * f1 - 36.0 * f2 + 16.0 * f3 - 3.0 * f4) * inv(12.0 * h);
    *out_d2 = (35.0 * f0 - 104.0 * f1 + 114.0 * f2 - 56.0 * f3 + 11.0 * f4) * inv(12.0 * h * h);
    if (out_f0)
        *out_f0 = f0;
}

#ifdef NB_HAVE_PLUMMER_AVX2
NB_PLUMMER_AVX2_INLINE void stencil_central_derivs_avx2(
    double f_m2, double f_m1, double f_0, double f_p1, double f_p2,
    double h, double* out_d1, double* out_d2)
{
    double d1_p1 =   1.0 * f_m2;
    double d1_p2 = - 8.0 * f_m1;
    double d1_p3 = - 1.0 * f_p2;
    double d1_p4 =   8.0 * f_p1;
    *out_d1 = (d1_p1 + d1_p2 + d1_p3 + d1_p4) * inv(12.0 * h);

    double d2_p1 = - 1.0 * f_p2;
    double d2_p2 =  16.0 * f_p1;
    double d2_p3 = -30.0 * f_0;
    double d2_p4 =  16.0 * f_m1;
    double d2_p5 = - 1.0 * f_m2;
    *out_d2 = (d2_p1 + d2_p2 + d2_p3 + d2_p4 + d2_p5) * inv(12.0 * h * h);
}

NB_PLUMMER_AVX2_INLINE void stencil_forward_derivs_avx2(
    double f0, double f1, double f2, double f3, double f4,
    double h, double* out_d1, double* out_d2)
{
    *out_d1 = (-25.0 * f0 + 48.0 * f1 - 36.0 * f2 + 16.0 * f3 - 3.0 * f4) * inv(12.0 * h);
    *out_d2 = (35.0 * f0 - 104.0 * f1 + 114.0 * f2 - 56.0 * f3 + 11.0 * f4) * inv(12.0 * h * h);
}

NB_PLUMMER_AVX2_INLINE void plummer_den_4plus1_avx2(
    __m256d vr4, double r_rem, double mass, double rscale,
    double out4[4], double* out_rem)
{
    const double c0 = (3.0 / (4.0 * M_PI)) * (mass / ((rscale * rscale) * rscale));
    const __m256d vone    = _mm256_set1_pd(1.0);
    const __m256d vrscale = _mm256_set1_pd(rscale);
    const __m256d vc0     = _mm256_set1_pd(c0);

    __m256d vq  = _mm256_div_pd(vr4, vrscale);
    __m256d vu  = _mm256_add_pd(vone, _mm256_mul_pd(vq, vq));
    __m256d vu2 = _mm256_mul_pd(vu, vu);
    __m256d vu3 = _mm256_mul_pd(vu2, vu);
    __m256d vu4 = _mm256_mul_pd(vu3, vu);
    __m256d vu5 = _mm256_mul_pd(vu4, vu);
    __m256d vs  = _mm256_sqrt_pd(vu5);
    __m256d vf4 = _mm256_mul_pd(vc0, _mm256_div_pd(vone, vs));
    _mm256_storeu_pd(out4, vf4);

    {
        double q  = r_rem / rscale;
        double u  = 1.0 + q * q;
        double u2 = u * u;
        double u3 = u2 * u;
        double u4 = u3 * u;
        double u5 = u4 * u;
        double s  = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(u5)));
        *out_rem  = c0 * (1.0 / s);
    }
}

NB_PLUMMER_AVX2_ENTRY void eval_plummer_pair_avx2(
    real x, const Dwarf* comp1, const Dwarf* comp2, mwbool isDark,
    real* out_d1_psi, real* out_d2_psi, real* out_pot_sum,
    real* out_d1_den, real* out_d2_den)
{
    const double h = 0.001;
    const double mass1 = comp1->mass;
    const double rs1   = comp1->scaleLength;
    const double rs1_2 = rs1 * rs1;
    const double mass2 = comp2->mass;
    const double rs2   = comp2->scaleLength;
    const double rs2_2 = rs2 * rs2;
    const int is_central = (x >= 2.0 * h);

    __m256d vr4;
    if (is_central)
        vr4 = _mm256_set_pd(x + 2.0 * h, x + h, x - h, x - 2.0 * h);
    else
        vr4 = _mm256_set_pd(x + 4.0 * h, x + 3.0 * h, x + 2.0 * h, x + h);

    __m256d vr4_sq = _mm256_mul_pd(vr4, vr4);
    double p1[4], p2[4], den4[4], p_rem[2], den_rem;

    __m256d vp1 = _mm256_div_pd(_mm256_set1_pd(mass1),
                                _mm256_sqrt_pd(_mm256_add_pd(vr4_sq, _mm256_set1_pd(rs1_2))));
    __m256d vp2 = _mm256_div_pd(_mm256_set1_pd(mass2),
                                _mm256_sqrt_pd(_mm256_add_pd(vr4_sq, _mm256_set1_pd(rs2_2))));
    _mm256_storeu_pd(p1, vp1);
    _mm256_storeu_pd(p2, vp2);

    {
        double x_sq = x * x;
        __m128d vpot_rem = _mm_div_pd(
            _mm_set_pd(mass2, mass1),
            _mm_sqrt_pd(_mm_add_pd(_mm_set1_pd(x_sq), _mm_set_pd(rs2_2, rs1_2))));
        _mm_storeu_pd(p_rem, vpot_rem);
    }

    const Dwarf* den_comp = !isDark ? comp1 : comp2;
    plummer_den_4plus1_avx2(vr4, x, den_comp->mass, den_comp->scaleLength, den4, &den_rem);

    double d1_pot1, d2_pot1, d1_pot2, d2_pot2;
    if (is_central)
    {
        stencil_central_derivs_avx2(p1[0], p1[1], p_rem[0], p1[2], p1[3], h, &d1_pot1, &d2_pot1);
        stencil_central_derivs_avx2(p2[0], p2[1], p_rem[1], p2[2], p2[3], h, &d1_pot2, &d2_pot2);
        stencil_central_derivs_avx2(den4[0], den4[1], den_rem, den4[2], den4[3], h, out_d1_den, out_d2_den);
    }
    else
    {
        stencil_forward_derivs_avx2(p_rem[0], p1[0], p1[1], p1[2], p1[3], h, &d1_pot1, &d2_pot1);
        stencil_forward_derivs_avx2(p_rem[1], p2[0], p2[1], p2[2], p2[3], h, &d1_pot2, &d2_pot2);
        stencil_forward_derivs_avx2(den_rem, den4[0], den4[1], den4[2], den4[3], h, out_d1_den, out_d2_den);
    }

    *out_d1_psi  = d1_pot1 + d1_pot2;
    *out_d2_psi  = d2_pot1 + d2_pot2;
    *out_pot_sum = p_rem[0] + p_rem[1];
}

NB_PLUMMER_AVX2_ENTRY void eval_plummer_pot_stencil_avx2(
    const Dwarf* comp, real x, real* out_d1, real* out_d2, real* out_f0)
{
    const double h = 0.001;
    const double mass = comp->mass;
    const double rs   = comp->scaleLength;
    const double rs2  = rs * rs;
    const int is_central = (x >= 2.0 * h);

    __m256d vr4;
    if (is_central)
        vr4 = _mm256_set_pd(x + 2.0 * h, x + h, x - h, x - 2.0 * h);
    else
        vr4 = _mm256_set_pd(x + 4.0 * h, x + 3.0 * h, x + 2.0 * h, x + h);

    double f4[4];
    __m256d vf4 = _mm256_div_pd(_mm256_set1_pd(mass),
                                _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(vr4, vr4), _mm256_set1_pd(rs2))));
    _mm256_storeu_pd(f4, vf4);
    double f0 = mass / _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x * x + rs2)));

    if (is_central)
        stencil_central_derivs_avx2(f4[0], f4[1], f0, f4[2], f4[3], h, out_d1, out_d2);
    else
        stencil_forward_derivs_avx2(f0, f4[0], f4[1], f4[2], f4[3], h, out_d1, out_d2);

    if (out_f0)
        *out_f0 = f0;
}

NB_PLUMMER_AVX2_ENTRY void eval_plummer_den_stencil_avx2(
    const Dwarf* comp, real x, real* out_d1, real* out_d2)
{
    const double h = 0.001;
    const int is_central = (x >= 2.0 * h);

    __m256d vr4;
    if (is_central)
        vr4 = _mm256_set_pd(x + 2.0 * h, x + h, x - h, x - 2.0 * h);
    else
        vr4 = _mm256_set_pd(x + 4.0 * h, x + 3.0 * h, x + 2.0 * h, x + h);

    double f4[4], f0;
    plummer_den_4plus1_avx2(vr4, x, comp->mass, comp->scaleLength, f4, &f0);

    if (is_central)
        stencil_central_derivs_avx2(f4[0], f4[1], f0, f4[2], f4[3], h, out_d1, out_d2);
    else
        stencil_forward_derivs_avx2(f0, f4[0], f4[1], f4[2], f4[3], h, out_d1, out_d2);
}
#endif /* NB_HAVE_PLUMMER_AVX2 */

#ifdef NB_HAVE_PLUMMER_AVX2
static int s_usePlummerAvx2 = -1;
#endif

static real fun(real ri, const Dwarf* comp1, const Dwarf* comp2, real energy, mwbool isDark)
{
    real first_deriv_density = 0.0;
    real second_deriv_density = 0.0;
    real denominator = 0.0; /*the demoninator of the distribution function: 1/sqrt(E-Psi)*/
    real first_deriv_psi;
    real second_deriv_psi;
    real pot_sum;

#ifdef NB_HAVE_PLUMMER_AVX2
    if (mw_unlikely(s_usePlummerAvx2 < 0))
    {
        s_usePlummerAvx2 = nbCpuUseAvx2();
    }
    if (mw_likely(s_usePlummerAvx2))
    {
        if (comp1->type == Plummer && comp2->type == Plummer)
        {
            eval_plummer_pair_avx2(ri, comp1, comp2, isDark,
                                   &first_deriv_psi, &second_deriv_psi, &pot_sum,
                                   &first_deriv_density, &second_deriv_density);
        }
        else
        {
            real d1_pot1, d2_pot1, pot1_0;
            real d1_pot2, d2_pot2, pot2_0;

            if (comp1->type == Plummer)
                eval_plummer_pot_stencil_avx2(comp1, ri, &d1_pot1, &d2_pot1, &pot1_0);
            else
                eval_derivs_and_val(get_potential, ri, comp1, &d1_pot1, &d2_pot1, &pot1_0);

            if (comp2->type == Plummer)
                eval_plummer_pot_stencil_avx2(comp2, ri, &d1_pot2, &d2_pot2, &pot2_0);
            else
                eval_derivs_and_val(get_potential, ri, comp2, &d1_pot2, &d2_pot2, &pot2_0);

            first_deriv_psi  = d1_pot1 + d1_pot2;
            second_deriv_psi = d2_pot1 + d2_pot2;
            pot_sum = pot1_0 + pot2_0;

            const Dwarf* den_comp = !isDark ? comp1 : comp2;
            if (den_comp->type == Plummer)
                eval_plummer_den_stencil_avx2(den_comp, ri, &first_deriv_density, &second_deriv_density);
            else
                eval_derivs_and_val(get_density, ri, den_comp, &first_deriv_density, &second_deriv_density, NULL);
        }
    }
    else
#endif
    {
        real d1_pot1, d2_pot1, pot1_0;
        real d1_pot2, d2_pot2, pot2_0;

        // Potential derivatives must be calculated with both components combined since the velocity is dependent on the total potential of the dwarf
        eval_derivs_and_val(get_potential, ri, comp1, &d1_pot1, &d2_pot1, &pot1_0);
        eval_derivs_and_val(get_potential, ri, comp2, &d1_pot2, &d2_pot2, &pot2_0);
        first_deriv_psi  = d1_pot1 + d1_pot2;
        second_deriv_psi = d2_pot1 + d2_pot2;
        pot_sum = pot1_0 + pot2_0;

        // Density derivatives must be calculated for each component so that baryons are not assigned dark matter velocities and vice versa
        if (!isDark) {
            eval_derivs_and_val(get_density, ri, comp1, &first_deriv_density, &second_deriv_density, NULL);
        } else {
            eval_derivs_and_val(get_density, ri, comp2, &first_deriv_density, &second_deriv_density, NULL);
        }
    }

    /*
    * Instead of calculating the second derivative of density with respect to -pot directly,
    * did product rule since both density and pot are functions of radius.
    */

    /*
     * we take the absolute value in the squareroot even though we shouldn't. We do this because there is a singularity in the
     * denom. After this occurs, the numbers in the squareroot become negative or: E-psi = neg because psi > E after the singularity.
     * we took the absolute value to avoid NANs from this. It is ok to do this because the alternative would be stopping the procedure
     * just before it goes to the singlularity. Either way, we over estimate or under estimate the denom by the same amount (the step size)
     */


    /*just in case*/
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
    if(first_deriv_psi == 0.0)
    {
#pragma GCC diagnostic pop
        first_deriv_psi = 1.0e-6;//this should be small enough
    }

    /*second derivative of density with respect to -potential (psi) */
    real dsqden_dpsisq = second_deriv_density * inv(first_deriv_psi) - first_deriv_density * second_deriv_psi * inv(sqr(first_deriv_psi));
    real diff = mw_fabs(energy - pot_sum);

    /*we don't want to have a 0 in the demon*/
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
    if(diff != 0.0)
    {
#pragma GCC diagnostic pop
        denominator = minushalf( diff );
    }
    else
    {
        /*if the r is exactly at the singularity then move it a small amount.*/
        denominator = minushalf( mw_fabs(energy - potential(ri + 0.0001, comp1, comp2) ) );
    }


    /*
     * the second derivative term should be divided by the first derivate of psi.
     * However, from changing from dpsi to dr we multiply by first derivative of psi.
     * Since these undo each other we left them out completely.
     */

    real func = dsqden_dpsisq * denominator;
    //printf("radius: %1f, energy: %1f, numerator: %1f, denom: %1f, func: %1f\n", ri, energy, dsqden_dpsisq, 1.0 / denominator, func);

    return func;

}

#if defined(NB_HAVE_PLUMMER_AVX2) && !defined(_OPENMP)
NB_PLUMMER_AVX2_INLINE void stencil_central_derivs_vec4_avx2(
    __m256d f_m2, __m256d f_m1, __m256d f_0, __m256d f_p1, __m256d f_p2,
    __m256d v_inv_12h, __m256d v_inv_12h2,
    __m256d* out_d1, __m256d* out_d2)
{
    const __m256d vm1  = _mm256_set1_pd(-1.0);
    const __m256d vm8  = _mm256_set1_pd(-8.0);
    const __m256d vp8  = _mm256_set1_pd(8.0);
    const __m256d vp16 = _mm256_set1_pd(16.0);
    const __m256d vm30 = _mm256_set1_pd(-30.0);

    __m256d d1_p1  = f_m2;
    __m256d d1_p2  = _mm256_mul_pd(vm8, f_m1);
    __m256d d1_p3  = _mm256_mul_pd(vm1, f_p2);
    __m256d d1_p4  = _mm256_mul_pd(vp8, f_p1);
    __m256d d1_sum = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(d1_p1, d1_p2), d1_p3), d1_p4);
    *out_d1 = _mm256_mul_pd(d1_sum, v_inv_12h);

    __m256d d2_p1  = _mm256_mul_pd(vm1,  f_p2);
    __m256d d2_p2  = _mm256_mul_pd(vp16, f_p1);
    __m256d d2_p3  = _mm256_mul_pd(vm30, f_0);
    __m256d d2_p4  = _mm256_mul_pd(vp16, f_m1);
    __m256d d2_p5  = _mm256_mul_pd(vm1,  f_m2);
    __m256d d2_sum = _mm256_add_pd(
                         _mm256_add_pd(
                             _mm256_add_pd(_mm256_add_pd(d2_p1, d2_p2), d2_p3),
                             d2_p4),
                         d2_p5);
    *out_d2 = _mm256_mul_pd(d2_sum, v_inv_12h2);
}

NB_PLUMMER_AVX2_INLINE __m256d plummer_pot_vec4_avx2(
    __m256d vr, __m256d v_mass, __m256d v_rs2)
{
    return _mm256_div_pd(
        v_mass,
        _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(vr, vr), v_rs2)));
}

NB_PLUMMER_AVX2_INLINE __m256d plummer_den_vec4_avx2(
    __m256d vr, __m256d v_c0, __m256d v_rs, __m256d v_one)
{
    __m256d vq  = _mm256_div_pd(vr, v_rs);
    __m256d vu  = _mm256_add_pd(v_one, _mm256_mul_pd(vq, vq));
    __m256d vu2 = _mm256_mul_pd(vu, vu);
    __m256d vu3 = _mm256_mul_pd(vu2, vu);
    __m256d vu4 = _mm256_mul_pd(vu3, vu);
    __m256d vu5 = _mm256_mul_pd(vu4, vu);
    __m256d vs  = _mm256_sqrt_pd(vu5);
    return _mm256_mul_pd(v_c0, _mm256_div_pd(v_one, vs));
}

NB_PLUMMER_AVX2_INLINE void plummer_pot_stencil_vec4_avx2(
    __m256d vr_m2, __m256d vr_m1, __m256d vr_0, __m256d vr_p1, __m256d vr_p2,
    __m256d v_mass, __m256d v_rs2,
    __m256d v_inv_12h, __m256d v_inv_12h2,
    __m256d* out_d1, __m256d* out_d2, __m256d* out_f0)
{
    __m256d f_m2 = plummer_pot_vec4_avx2(vr_m2, v_mass, v_rs2);
    __m256d f_m1 = plummer_pot_vec4_avx2(vr_m1, v_mass, v_rs2);
    __m256d f_0  = plummer_pot_vec4_avx2(vr_0,  v_mass, v_rs2);
    __m256d f_p1 = plummer_pot_vec4_avx2(vr_p1, v_mass, v_rs2);
    __m256d f_p2 = plummer_pot_vec4_avx2(vr_p2, v_mass, v_rs2);

    stencil_central_derivs_vec4_avx2(f_m2, f_m1, f_0, f_p1, f_p2,
                                     v_inv_12h, v_inv_12h2, out_d1, out_d2);
    *out_f0 = f_0;
}

NB_PLUMMER_AVX2_INLINE void plummer_den_stencil_vec4_avx2(
    __m256d vr_m2, __m256d vr_m1, __m256d vr_0, __m256d vr_p1, __m256d vr_p2,
    __m256d v_c0, __m256d v_rs, __m256d v_one,
    __m256d v_inv_12h, __m256d v_inv_12h2,
    __m256d* out_d1, __m256d* out_d2)
{
    __m256d f_m2 = plummer_den_vec4_avx2(vr_m2, v_c0, v_rs, v_one);
    __m256d f_m1 = plummer_den_vec4_avx2(vr_m1, v_c0, v_rs, v_one);
    __m256d f_0  = plummer_den_vec4_avx2(vr_0,  v_c0, v_rs, v_one);
    __m256d f_p1 = plummer_den_vec4_avx2(vr_p1, v_c0, v_rs, v_one);
    __m256d f_p2 = plummer_den_vec4_avx2(vr_p2, v_c0, v_rs, v_one);

    stencil_central_derivs_vec4_avx2(f_m2, f_m1, f_0, f_p1, f_p2,
                                     v_inv_12h, v_inv_12h2, out_d1, out_d2);
}

/* Evaluates 4 independent quadrature nodes across the entire Plummer+Plummer integrand in AVX2 (bit-identical to scalar fun()). */
NB_PLUMMER_AVX2_INLINE void eval_plummer_pair_batch4_avx2(
    const double r4[4], double out4[4],
    const Dwarf* comp1, const Dwarf* comp2, real energy, mwbool isDark,
    __m256d v_mass1, __m256d v_rs1_2, __m256d v_mass2, __m256d v_rs2_2,
    __m256d v_den_c0, __m256d v_den_rs,
    __m256d v_energy, __m256d v_h, __m256d v_2h,
    __m256d v_inv_12h, __m256d v_inv_12h2)
{
    __m256d vx = _mm256_loadu_pd(r4);
    /* Fall back lane-by-lane if any node triggers the near-origin forward stencil (ri < 2h). */
    int central_mask = _mm256_movemask_pd(_mm256_cmp_pd(vx, v_2h, _CMP_GE_OQ));
    if (mw_unlikely(central_mask != 0xF))
    {
        for (int j = 0; j < 4; ++j)
        {
            out4[j] = fun(r4[j], comp1, comp2, energy, isDark);
        }
        return;
    }

    __m256d vr_m2 = _mm256_sub_pd(vx, v_2h);
    __m256d vr_m1 = _mm256_sub_pd(vx, v_h);
    __m256d vr_p1 = _mm256_add_pd(vx, v_h);
    __m256d vr_p2 = _mm256_add_pd(vx, v_2h);

    __m256d d1_pot1, d2_pot1, pot1_0;
    __m256d d1_pot2, d2_pot2, pot2_0;
    plummer_pot_stencil_vec4_avx2(vr_m2, vr_m1, vx, vr_p1, vr_p2,
                                  v_mass1, v_rs1_2, v_inv_12h, v_inv_12h2,
                                  &d1_pot1, &d2_pot1, &pot1_0);
    plummer_pot_stencil_vec4_avx2(vr_m2, vr_m1, vx, vr_p1, vr_p2,
                                  v_mass2, v_rs2_2, v_inv_12h, v_inv_12h2,
                                  &d1_pot2, &d2_pot2, &pot2_0);

    __m256d v_d1_psi  = _mm256_add_pd(d1_pot1, d1_pot2);
    __m256d v_d2_psi  = _mm256_add_pd(d2_pot1, d2_pot2);
    __m256d v_pot_sum = _mm256_add_pd(pot1_0,  pot2_0);

    const __m256d v_one  = _mm256_set1_pd(1.0);
    const __m256d v_zero = _mm256_setzero_pd();

    __m256d v_d1_den, v_d2_den;
    plummer_den_stencil_vec4_avx2(vr_m2, vr_m1, vx, vr_p1, vr_p2,
                                  v_den_c0, v_den_rs, v_one,
                                  v_inv_12h, v_inv_12h2,
                                  &v_d1_den, &v_d2_den);

    __m256d mask_d1_zero = _mm256_cmp_pd(v_d1_psi, v_zero, _CMP_EQ_OQ);
    v_d1_psi = _mm256_blendv_pd(v_d1_psi, _mm256_set1_pd(1.0e-6), mask_d1_zero);

    __m256d v_inv_d1    = _mm256_div_pd(v_one, v_d1_psi);
    __m256d v_d1_sq     = _mm256_mul_pd(v_d1_psi, v_d1_psi);
    __m256d v_inv_d1_sq = _mm256_div_pd(v_one, v_d1_sq);
    __m256d v_term1     = _mm256_mul_pd(v_d2_den, v_inv_d1);
    __m256d v_term2     = _mm256_mul_pd(_mm256_mul_pd(v_d1_den, v_d2_psi), v_inv_d1_sq);
    __m256d v_dsqden    = _mm256_sub_pd(v_term1, v_term2);

    const __m256d v_sign_bit = _mm256_set1_pd(-0.0);
    __m256d v_diff      = _mm256_andnot_pd(v_sign_bit, _mm256_sub_pd(v_energy, v_pot_sum));
    __m256d mask_sing   = _mm256_cmp_pd(v_diff, v_zero, _CMP_EQ_OQ);
    int sing_mask       = _mm256_movemask_pd(mask_sing);

    /* Guard zero lanes before sqrt/div; those lanes are evaluated via scalar fun(). */
    __m256d v_safe_diff = _mm256_blendv_pd(v_diff, v_one, mask_sing);
    __m256d v_denom     = _mm256_div_pd(v_one, _mm256_sqrt_pd(v_safe_diff));
    __m256d v_func      = _mm256_mul_pd(v_dsqden, v_denom);
    _mm256_storeu_pd(out4, v_func);

    if (mw_unlikely(sing_mask != 0))
    {
        for (int j = 0; j < 4; ++j)
        {
            if (sing_mask & (1 << j))
            {
                out4[j] = fun(r4[j], comp1, comp2, energy, isDark);
            }
        }
    }
}

/* Streaming 4-interval (12-node = 3 x 4-wide AVX2 batches) Gauss-Legendre quadrature for Plummer+Plummer pairs. */
NB_PLUMMER_AVX2_ENTRY real gauss_quad_plummer_pair_avx2(
    real lower, real upper, const Dwarf* comp1, const Dwarf* comp2, real energy, mwbool isDark)
{
    real intv = 0.0;
    real a = 0.0, b = 0.0;

    if (lower > upper)
    {
        a = upper;
        b = lower;
    }
    else
    {
        a = lower;
        b = upper;
    }

    real benchmark = 1.5 * a;
    real Ng = 100.0;
    real hg = (benchmark - a) / (Ng);
    real lowerg = a;
    real upperg = lowerg + hg;

    real coef2 = (lowerg + upperg) / 2.0;
    real coef1 = (upperg - lowerg) / 2.0;
    const real c1 = 5.0 / 9.0;
    const real c2 = 8.0 / 9.0;
    const real c3 = 5.0 / 9.0;
    const real x1 = -mw_sqrt(3.0 / 5.0);
    const real x3 = mw_sqrt(3.0 / 5.0);
    real x1n = (coef1 * x1 + coef2);
    real x2n = (coef2);
    real x3n = (coef1 * x3 + coef2);
    int counter = 0;

    const double h        = 0.001;
    const double mass1    = comp1->mass;
    const double rs1      = comp1->scaleLength;
    const double rs1_2    = rs1 * rs1;
    const double mass2    = comp2->mass;
    const double rs2      = comp2->scaleLength;
    const double rs2_2    = rs2 * rs2;
    const Dwarf* den_comp = !isDark ? comp1 : comp2;
    const double den_rs   = den_comp->scaleLength;
    const double den_c0   = (3.0 / (4.0 * M_PI)) * (den_comp->mass / ((den_rs * den_rs) * den_rs));

    const __m256d v_mass1    = _mm256_set1_pd(mass1);
    const __m256d v_rs1_2    = _mm256_set1_pd(rs1_2);
    const __m256d v_mass2    = _mm256_set1_pd(mass2);
    const __m256d v_rs2_2    = _mm256_set1_pd(rs2_2);
    const __m256d v_den_c0   = _mm256_set1_pd(den_c0);
    const __m256d v_den_rs   = _mm256_set1_pd(den_rs);
    const __m256d v_energy   = _mm256_set1_pd(energy);
    const __m256d v_h        = _mm256_set1_pd(h);
    const __m256d v_2h       = _mm256_set1_pd(2.0 * h);
    const __m256d v_inv_12h  = _mm256_set1_pd(inv(12.0 * h));
    const __m256d v_inv_12h2 = _mm256_set1_pd(inv(12.0 * h * h));

    double nodes[12];
    double fv[12];
    double cfs[4];
    int nBuf = 0;

    while (1)
    {
        nodes[3 * nBuf + 0] = x1n;
        nodes[3 * nBuf + 1] = x2n;
        nodes[3 * nBuf + 2] = x3n;
        cfs[nBuf] = coef1;
        nBuf++;

        lowerg = upperg;
        upperg = upperg + hg;
        coef2 = (lowerg + upperg) / 2.0;
        coef1 = (upperg - lowerg) / 2.0;

        x1n = ((coef1) * x1 + coef2);
        x2n = (coef2);
        x3n = ((coef1) * x3 + coef2);

        if (lowerg > benchmark)
        {
            Ng = 10.0;
            hg = (b - benchmark) / (Ng);
        }

        int done = 0;
        if (upper > lower)
        {
            if (lowerg >= upper)
            {
                done = 1;
            }
        }
        else if (lower > upper)
        {
            if (lowerg >= lower)
            {
                done = 1;
            }
        }

        if (!done)
        {
            if (counter > 100000)
            {
                done = 1;
            }
            else
            {
                counter++;
            }
        }

        if (nBuf == 4 || done)
        {
            const int nNodes = 3 * nBuf;
            int idx = 0;
            for (; idx + 4 <= nNodes; idx += 4)
            {
                eval_plummer_pair_batch4_avx2(
                    &nodes[idx], &fv[idx],
                    comp1, comp2, energy, isDark,
                    v_mass1, v_rs1_2, v_mass2, v_rs2_2,
                    v_den_c0, v_den_rs,
                    v_energy, v_h, v_2h, v_inv_12h, v_inv_12h2);
            }
            for (; idx < nNodes; ++idx)
            {
                fv[idx] = fun(nodes[idx], comp1, comp2, energy, isDark);
            }

            for (int k = 0; k < nBuf; ++k)
            {
                const real cf = cfs[k];
                intv = intv + c1 * fv[3 * k + 0] * cf +
                              c2 * fv[3 * k + 1] * cf +
                              c3 * fv[3 * k + 2] * cf;
            }
            nBuf = 0;

            if (done)
            {
                break;
            }
        }
    }

    if (lower > upper)
    {
        intv *= -1.0;
    }

    return intv;
}

#if defined(NB_HAVE_PLUMMER_AVX512)
static int s_usePlummerAvx512 = -1;

NB_PLUMMER_AVX512_INLINE void stencil_central_derivs_vec8_avx512(
    __m512d f_m2, __m512d f_m1, __m512d f_0, __m512d f_p1, __m512d f_p2,
    __m512d v_inv_12h, __m512d v_inv_12h2,
    __m512d* out_d1, __m512d* out_d2)
{
    const __m512d vm1  = _mm512_set1_pd(-1.0);
    const __m512d vm8  = _mm512_set1_pd(-8.0);
    const __m512d vp8  = _mm512_set1_pd(8.0);
    const __m512d vp16 = _mm512_set1_pd(16.0);
    const __m512d vm30 = _mm512_set1_pd(-30.0);

    __m512d d1_p1  = f_m2;
    __m512d d1_p2  = _mm512_mul_pd(vm8, f_m1);
    __m512d d1_p3  = _mm512_mul_pd(vm1, f_p2);
    __m512d d1_p4  = _mm512_mul_pd(vp8, f_p1);
    __m512d d1_sum = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(d1_p1, d1_p2), d1_p3), d1_p4);
    *out_d1 = _mm512_mul_pd(d1_sum, v_inv_12h);

    __m512d d2_p1  = _mm512_mul_pd(vm1,  f_p2);
    __m512d d2_p2  = _mm512_mul_pd(vp16, f_p1);
    __m512d d2_p3  = _mm512_mul_pd(vm30, f_0);
    __m512d d2_p4  = _mm512_mul_pd(vp16, f_m1);
    __m512d d2_p5  = _mm512_mul_pd(vm1,  f_m2);
    __m512d d2_sum = _mm512_add_pd(
                         _mm512_add_pd(
                             _mm512_add_pd(_mm512_add_pd(d2_p1, d2_p2), d2_p3),
                             d2_p4),
                         d2_p5);
    *out_d2 = _mm512_mul_pd(d2_sum, v_inv_12h2);
}

NB_PLUMMER_AVX512_INLINE __m512d plummer_pot_vec8_avx512(
    __m512d vr, __m512d v_mass, __m512d v_rs2)
{
    return _mm512_div_pd(
        v_mass,
        _mm512_sqrt_pd(_mm512_add_pd(_mm512_mul_pd(vr, vr), v_rs2)));
}

NB_PLUMMER_AVX512_INLINE __m512d plummer_den_vec8_avx512(
    __m512d vr, __m512d v_c0, __m512d v_rs, __m512d v_one)
{
    __m512d vq  = _mm512_div_pd(vr, v_rs);
    __m512d vu  = _mm512_add_pd(v_one, _mm512_mul_pd(vq, vq));
    __m512d vu2 = _mm512_mul_pd(vu, vu);
    __m512d vu3 = _mm512_mul_pd(vu2, vu);
    __m512d vu4 = _mm512_mul_pd(vu3, vu);
    __m512d vu5 = _mm512_mul_pd(vu4, vu);
    __m512d vs  = _mm512_sqrt_pd(vu5);
    return _mm512_mul_pd(v_c0, _mm512_div_pd(v_one, vs));
}

NB_PLUMMER_AVX512_INLINE void plummer_pot_stencil_vec8_avx512(
    __m512d vr_m2, __m512d vr_m1, __m512d vr_0, __m512d vr_p1, __m512d vr_p2,
    __m512d v_mass, __m512d v_rs2,
    __m512d v_inv_12h, __m512d v_inv_12h2,
    __m512d* out_d1, __m512d* out_d2, __m512d* out_f0)
{
    __m512d f_m2 = plummer_pot_vec8_avx512(vr_m2, v_mass, v_rs2);
    __m512d f_m1 = plummer_pot_vec8_avx512(vr_m1, v_mass, v_rs2);
    __m512d f_0  = plummer_pot_vec8_avx512(vr_0,  v_mass, v_rs2);
    __m512d f_p1 = plummer_pot_vec8_avx512(vr_p1, v_mass, v_rs2);
    __m512d f_p2 = plummer_pot_vec8_avx512(vr_p2, v_mass, v_rs2);

    stencil_central_derivs_vec8_avx512(f_m2, f_m1, f_0, f_p1, f_p2,
                                       v_inv_12h, v_inv_12h2, out_d1, out_d2);
    *out_f0 = f_0;
}

NB_PLUMMER_AVX512_INLINE void plummer_den_stencil_vec8_avx512(
    __m512d vr_m2, __m512d vr_m1, __m512d vr_0, __m512d vr_p1, __m512d vr_p2,
    __m512d v_c0, __m512d v_rs, __m512d v_one,
    __m512d v_inv_12h, __m512d v_inv_12h2,
    __m512d* out_d1, __m512d* out_d2)
{
    __m512d f_m2 = plummer_den_vec8_avx512(vr_m2, v_c0, v_rs, v_one);
    __m512d f_m1 = plummer_den_vec8_avx512(vr_m1, v_c0, v_rs, v_one);
    __m512d f_0  = plummer_den_vec8_avx512(vr_0,  v_c0, v_rs, v_one);
    __m512d f_p1 = plummer_den_vec8_avx512(vr_p1, v_c0, v_rs, v_one);
    __m512d f_p2 = plummer_den_vec8_avx512(vr_p2, v_c0, v_rs, v_one);

    stencil_central_derivs_vec8_avx512(f_m2, f_m1, f_0, f_p1, f_p2,
                                       v_inv_12h, v_inv_12h2, out_d1, out_d2);
}

NB_PLUMMER_AVX512_INLINE void eval_plummer_pair_batch8_avx512(
    const double r8[8], double out8[8],
    const Dwarf* comp1, const Dwarf* comp2, real energy, mwbool isDark,
    __m512d v_mass1, __m512d v_rs1_2, __m512d v_mass2, __m512d v_rs2_2,
    __m512d v_den_c0, __m512d v_den_rs,
    __m512d v_energy, __m512d v_h, __m512d v_2h,
    __m512d v_inv_12h, __m512d v_inv_12h2)
{
    __m512d vx = _mm512_loadu_pd(r8);
    __mmask8 central_mask = _mm512_cmp_pd_mask(vx, v_2h, _CMP_GE_OQ);
    if (mw_unlikely(central_mask != 0xFFu))
    {
        for (int j = 0; j < 8; ++j)
        {
            out8[j] = fun(r8[j], comp1, comp2, energy, isDark);
        }
        return;
    }

    __m512d vr_m2 = _mm512_sub_pd(vx, v_2h);
    __m512d vr_m1 = _mm512_sub_pd(vx, v_h);
    __m512d vr_p1 = _mm512_add_pd(vx, v_h);
    __m512d vr_p2 = _mm512_add_pd(vx, v_2h);

    __m512d d1_pot1, d2_pot1, pot1_0;
    __m512d d1_pot2, d2_pot2, pot2_0;
    plummer_pot_stencil_vec8_avx512(vr_m2, vr_m1, vx, vr_p1, vr_p2,
                                    v_mass1, v_rs1_2, v_inv_12h, v_inv_12h2,
                                    &d1_pot1, &d2_pot1, &pot1_0);
    plummer_pot_stencil_vec8_avx512(vr_m2, vr_m1, vx, vr_p1, vr_p2,
                                    v_mass2, v_rs2_2, v_inv_12h, v_inv_12h2,
                                    &d1_pot2, &d2_pot2, &pot2_0);

    __m512d v_d1_psi  = _mm512_add_pd(d1_pot1, d1_pot2);
    __m512d v_d2_psi  = _mm512_add_pd(d2_pot1, d2_pot2);
    __m512d v_pot_sum = _mm512_add_pd(pot1_0,  pot2_0);

    const __m512d v_one  = _mm512_set1_pd(1.0);
    const __m512d v_zero = _mm512_setzero_pd();

    __m512d v_d1_den, v_d2_den;
    plummer_den_stencil_vec8_avx512(vr_m2, vr_m1, vx, vr_p1, vr_p2,
                                    v_den_c0, v_den_rs, v_one,
                                    v_inv_12h, v_inv_12h2,
                                    &v_d1_den, &v_d2_den);

    __mmask8 mask_d1_zero = _mm512_cmp_pd_mask(v_d1_psi, v_zero, _CMP_EQ_OQ);
    v_d1_psi = _mm512_mask_blend_pd(mask_d1_zero, v_d1_psi, _mm512_set1_pd(1.0e-6));

    __m512d v_inv_d1    = _mm512_div_pd(v_one, v_d1_psi);
    __m512d v_d1_sq     = _mm512_mul_pd(v_d1_psi, v_d1_psi);
    __m512d v_inv_d1_sq = _mm512_div_pd(v_one, v_d1_sq);
    __m512d v_term1     = _mm512_mul_pd(v_d2_den, v_inv_d1);
    __m512d v_term2     = _mm512_mul_pd(_mm512_mul_pd(v_d1_den, v_d2_psi), v_inv_d1_sq);
    __m512d v_dsqden    = _mm512_sub_pd(v_term1, v_term2);

    const __m512i v_abs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
    __m512d v_diff_raw  = _mm512_sub_pd(v_energy, v_pot_sum);
    __m512d v_diff      = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v_diff_raw), v_abs_mask));
    __mmask8 mask_sing  = _mm512_cmp_pd_mask(v_diff, v_zero, _CMP_EQ_OQ);

    __m512d v_safe_diff = _mm512_mask_blend_pd(mask_sing, v_diff, v_one);
    __m512d v_denom     = _mm512_div_pd(v_one, _mm512_sqrt_pd(v_safe_diff));
    __m512d v_func      = _mm512_mul_pd(v_dsqden, v_denom);
    _mm512_storeu_pd(out8, v_func);

    if (mw_unlikely(mask_sing != 0u))
    {
        for (int j = 0; j < 8; ++j)
        {
            if (mask_sing & (1u << j))
            {
                out8[j] = fun(r8[j], comp1, comp2, energy, isDark);
            }
        }
    }
}

/* Streaming 8-interval (24-node = 3 x 8-wide AVX-512F batches) Gauss-Legendre quadrature for Plummer+Plummer pairs. */
NB_PLUMMER_AVX512_ENTRY real gauss_quad_plummer_pair_avx512(
    real lower, real upper, const Dwarf* comp1, const Dwarf* comp2, real energy, mwbool isDark)
{
    real intv = 0.0;
    real a = (lower > upper) ? upper : lower;
    real b = (lower > upper) ? lower : upper;

    real benchmark = 1.5 * a;
    real Ng = 100.0;
    real hg = (benchmark - a) / (Ng);
    real lowerg = a;
    real upperg = lowerg + hg;

    real coef2 = (lowerg + upperg) / 2.0;
    real coef1 = (upperg - lowerg) / 2.0;
    const real c1 = 5.0 / 9.0;
    const real c2 = 8.0 / 9.0;
    const real c3 = 5.0 / 9.0;
    const real x1 = -mw_sqrt(3.0 / 5.0);
    const real x3 = mw_sqrt(3.0 / 5.0);
    real x1n = (coef1 * x1 + coef2);
    real x2n = (coef2);
    real x3n = (coef1 * x3 + coef2);
    int counter = 0;

    const double h        = 0.001;
    const double mass1    = comp1->mass;
    const double rs1      = comp1->scaleLength;
    const double rs1_2    = rs1 * rs1;
    const double mass2    = comp2->mass;
    const double rs2      = comp2->scaleLength;
    const double rs2_2    = rs2 * rs2;
    const Dwarf* den_comp = !isDark ? comp1 : comp2;
    const double den_rs   = den_comp->scaleLength;
    const double den_c0   = (3.0 / (4.0 * M_PI)) * (den_comp->mass / ((den_rs * den_rs) * den_rs));

    const __m512d v_mass1    = _mm512_set1_pd(mass1);
    const __m512d v_rs1_2    = _mm512_set1_pd(rs1_2);
    const __m512d v_mass2    = _mm512_set1_pd(mass2);
    const __m512d v_rs2_2    = _mm512_set1_pd(rs2_2);
    const __m512d v_den_c0   = _mm512_set1_pd(den_c0);
    const __m512d v_den_rs   = _mm512_set1_pd(den_rs);
    const __m512d v_energy   = _mm512_set1_pd(energy);
    const __m512d v_h        = _mm512_set1_pd(h);
    const __m512d v_2h       = _mm512_set1_pd(2.0 * h);
    const __m512d v_inv_12h  = _mm512_set1_pd(inv(12.0 * h));
    const __m512d v_inv_12h2 = _mm512_set1_pd(inv(12.0 * h * h));

    double nodes[24];
    double fv[24];
    double cfs[8];
    int nBuf = 0;

    while (1)
    {
        nodes[3 * nBuf + 0] = x1n;
        nodes[3 * nBuf + 1] = x2n;
        nodes[3 * nBuf + 2] = x3n;
        cfs[nBuf] = coef1;
        nBuf++;

        lowerg = upperg;
        upperg = upperg + hg;
        coef2 = (lowerg + upperg) / 2.0;
        coef1 = (upperg - lowerg) / 2.0;

        x1n = ((coef1) * x1 + coef2);
        x2n = (coef2);
        x3n = ((coef1) * x3 + coef2);

        if (lowerg > benchmark)
        {
            Ng = 10.0;
            hg = (b - benchmark) / (Ng);
        }

        int done = 0;
        if (upper > lower)
        {
            if (lowerg >= upper) done = 1;
        }
        else if (lower > upper)
        {
            if (lowerg >= lower) done = 1;
        }

        if (!done)
        {
            if (counter > 100000) done = 1;
            else counter++;
        }

        if (nBuf == 8 || done)
        {
            const int nNodes = 3 * nBuf;
            int idx = 0;
            for (; idx + 8 <= nNodes; idx += 8)
            {
                eval_plummer_pair_batch8_avx512(
                    &nodes[idx], &fv[idx],
                    comp1, comp2, energy, isDark,
                    v_mass1, v_rs1_2, v_mass2, v_rs2_2,
                    v_den_c0, v_den_rs,
                    v_energy, v_h, v_2h, v_inv_12h, v_inv_12h2);
            }
            for (; idx < nNodes; ++idx)
            {
                fv[idx] = fun(nodes[idx], comp1, comp2, energy, isDark);
            }

            for (int k = 0; k < nBuf; ++k)
            {
                const real cf = cfs[k];
                intv = intv + c1 * fv[3 * k + 0] * cf +
                              c2 * fv[3 * k + 1] * cf +
                              c3 * fv[3 * k + 2] * cf;
            }
            nBuf = 0;

            if (done)
                break;
        }
    }

    if (lower > upper)
        intv *= -1.0;

    return intv;
}
#endif /* NB_HAVE_PLUMMER_AVX512 */
#endif /* NB_HAVE_PLUMMER_AVX2 && !_OPENMP */

static inline real find_upperlimit_r(const Dwarf* comp1, const Dwarf* comp2, real energy, real search_range, real r)
{
    int counter = 0;
    real upperlimit_r = 0.0;

    do
    {
        upperlimit_r = root_finder(potential, comp1, comp2, energy, 0.0, search_range);

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
        if(isinf(upperlimit_r) == FALSE && upperlimit_r != 0.0 && isnan(upperlimit_r) == FALSE){break;}
#pragma GCC diagnostic pop

        counter++;

        if(counter > 100)
        {
            upperlimit_r = r;
            break;
        }

    }while(1);

    return mw_fabs(upperlimit_r);
}

static real dist_fun(real v, real r, const Dwarf* comp1, const Dwarf* comp2, mwbool isDark)
{
    /*This returns the value of the distribution function*/

    //-------------------------------
    real mass_l   = comp1->mass; //comp1[0]; /*mass of the light component*/
    real mass_d   = comp2->mass; //comp2[0]; /*mass of the dark component*/
    real rscale_l = comp1->scaleLength; //comp1[1]; /*scale radius of the light component*/
    real rscale_d = comp2->scaleLength; //comp2[1]; /*scale radius of the dark component*/
    //-------------------------------


    real distribution_function = 0.0;
//     real cons = inv( (mw_sqrt(8.0) * sqr(M_PI)) );
    const real cons = 0.03582244801567226;
    real energy = 0.0;
    real upperlimit_r = 0.0;
    real lowerlimit_r = 0.0;
    int counter = 0;
    real search_range = 0.0;

    /*energy as defined in binney*/
    energy = potential(r, comp1, comp2) - 0.5 * v * v;

    /*this starting point is 20 times where the dark matter component is equal to the energy, since the dark matter dominates unless there is no dark matter component*/
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
    if (mass_d == 0) {
#pragma GCC diagnostic pop
        search_range = 20.0 * mw_sqrt( mw_fabs( sqr(mass_l / energy) - sqr(rscale_l) ));
    } else {
        search_range = 20.0 * mw_sqrt( mw_fabs( sqr(mass_d / energy) - sqr(rscale_d) ));
    }

    /*dynamic search range*/
    /* This is done this way because we are searching for the r' where:
     * psi(r') = energy = psi(r) - .5 v^2
     * since psi is a positive quantity, the right hand side is always less than/equal to psi(r),
     * this corresponds to larger r (smaller psi). Therefore,
     * as long as the psi(r') > energy we continue to expand the search range
     * in order to have that energy inside the search range,
     * we want to be able to find a root within the search range, so we make sure that the range includes the root.
     * By this, we mean that we want to find a root within a range (r1, r2), where
     * psi(r1) > energy and psi(r2) < energy
     */

    if (comp1->type != King && comp2->type != King) {
        while(potential(search_range, comp1, comp2) > energy)
        {
            search_range = 100.0 * search_range;
            if(counter > 100)
            {
                search_range = 100.0 * (rscale_l + rscale_d);//default
                break;
            }
            counter++;
        }
        upperlimit_r = find_upperlimit_r(comp1, comp2, energy, search_range, r);
        /* This lowerlimit should be good enough. In the important case where the upperlimit is small (close to the singularity in the integrand)
        * then 5 times it is already where the integrand is close to 0 since it goes to 0 quickly.
        */
        lowerlimit_r = 10.0 * (upperlimit_r);

        /*This calls guassian quad to integrate the function for a given energy*/
        real quad_integral;
#if defined(NB_HAVE_PLUMMER_AVX2) && !defined(_OPENMP)
        int use_avx512_pair = 0;
        int use_avx2_pair = 0;
        if (comp1->type == Plummer && comp2->type == Plummer)
        {
#if defined(NB_HAVE_PLUMMER_AVX512)
            if (mw_unlikely(s_usePlummerAvx512 < 0))
            {
                s_usePlummerAvx512 = nbCpuUseAvx512ForSetup();
            }
            use_avx512_pair = s_usePlummerAvx512;
#endif
            if (!use_avx512_pair)
            {
                if (mw_unlikely(s_usePlummerAvx2 < 0))
                {
                    s_usePlummerAvx2 = nbCpuUseAvx2();
                }
                use_avx2_pair = s_usePlummerAvx2;
            }
        }
#if defined(NB_HAVE_PLUMMER_AVX512)
        if (use_avx512_pair)
        {
            quad_integral = gauss_quad_plummer_pair_avx512(lowerlimit_r, upperlimit_r, comp1, comp2, energy, isDark);
        }
        else
#endif
        if (use_avx2_pair)
        {
            quad_integral = gauss_quad_plummer_pair_avx2(lowerlimit_r, upperlimit_r, comp1, comp2, energy, isDark);
        }
        else
#endif
        {
            quad_integral = gauss_quad(fun, lowerlimit_r, upperlimit_r, comp1, comp2, energy, isDark);
        }
        distribution_function = v * v * cons * quad_integral;
    } else {
        real king_energy, rho1, sig;
        if (comp1->type == King && comp1->mass > 0.0) {
            king_energy = energy + comp1->phi0; // phi0 in definition of relative energy is nonzero for king profile
            rho1 = comp1->rho1;
            sig = comp1->sigma;
        } else if (comp2->type == King && comp2->mass > 0.0) {
            king_energy = energy + comp2->phi0;
            rho1 = comp2->rho1;
            sig = comp2->sigma;
        }
        
        real king_df = rho1*minusthreehalves(2 * M_PI * sig * sig)*(mw_exp(king_energy/(sig * sig)) - 1.0);

        distribution_function = v * v * king_df;
    }
    return distribution_function;
}

/*      SAMPLING FUNCTIONS      */
static inline real r_mag(dsfmt_t* dsfmtState, const Dwarf* comp, real rho_max, real bound)
{
    int counter = 0;
    real r = 0.0, u = 0.0, val = 0.0;

    /*this technically calls the massless density but that is fine because
    * the masses would cancel in the denom since
    * we are sampling the one component model.
    */

    /* the sampling is protected from r = 0. if profiles have a singularity there they would return inf or NANs
     * this would not satisfy the break conidition so it would choose another r.
     * if counter limit is reached r = 0 is returned which isn't accepted in the calling function so sampling is redone.
     */
    while (1)
    {
        r = (real)mwXrandom(dsfmtState, 0.0, 1.0) * bound;
        u = (real)mwXrandom(dsfmtState, 0.0, 1.0);
        val = r * r * get_density(comp, r);
        if(val / rho_max > u)
        {
            break;
        }

        if(counter > 1000)
        {
            r = 0;
            break;
        }
        else
        {
            counter++;
        }
    }
    return r;
}

static inline real vel_mag(real r, const Dwarf* comp1, const Dwarf* comp2, mwbool isDark ,dsfmt_t* dsfmtState)
{

    /*
     * WE TOOK IN MASS IN SIMULATION UNITS, WHICH HAVE THE UNITS OF KPC^3/GY^2
     * LENGTH IN KPC AND TIME IN GY THEREFORE, THE velocities ARE OUTPUTING IN KPC/GY
     * THIS IS EQUAL TO 0.977813107 KM/S
     */


    int counter = 0;
    real v = 0.0, u = 0.0, d = 0.0;

    /* having the upper limit as exactly v_esc is bad since the dist fun seems to blow up there for small r. */
    real v_esc = 0.0;
    real potential_offset = 0.0; // phi_0 in the definition for relative energy
    
    // This logic is okay since King model is 1 component for now (only 1 comp mass is nonzero)
    if (comp1->type == King && comp1->mass > 0.0) {
        potential_offset = -(comp1->mass)/(comp1->r_t);
    } else if (comp2->type == King && comp2->mass > 0.0) {
        potential_offset = -(comp2->mass)/(comp2->r_t);
    }
    v_esc = 0.99 * mw_sqrt( mw_fabs(2.0 * (potential( r, comp1, comp2) + potential_offset)) );

    real dist_max = max_finder(dist_fun, r, comp1, comp2, isDark, 0.0, 0.5 * v_esc, v_esc, 10, 1.0e-2);
    while(1)
    {
        v = (real)mwXrandom(dsfmtState, 0.0, 1.0) * v_esc;
        u = (real)mwXrandom(dsfmtState, 0.0, 1.0);
        d = dist_fun(v, r, comp1, comp2, isDark);

        if(mw_fabs(d / dist_max) > u)
        {
            break;
        }

        if(counter > 1000)
        {
            v = 0;
            break;
        }
        else
        {
            counter++;
        }
    }

    return v; //kpc/Gyr
}

static inline mwvector get_components(dsfmt_t* dsfmtState, real rad)
{
    /* assigns angles. Allows for non-circular orbits.*/
    /* have to sample in this way because sampling angles and then converting
     * to xyz leads to strong dependence on the rad, which could lead to bunching
     * at the poles.
     */
    real r_sq = 0.0, r_scaling = 0.0;
    mwvector vec = ZERO_VECTOR;

    do
    {
        vec = mwRandomUnitPoint(dsfmtState); /* pick point in NDIM-space */
        r_sq = mw_sqrv(vec);                 /* compute radius squared */
    }
    while (r_sq > 1.0);                      /* reject if outside unit sphere */

    r_scaling = rad / mw_sqrt(r_sq);         /* compute scaling factor */
    mw_incmulvs(vec, r_scaling);             /* rescale to radius given */

    /* this is r * (u_vec / |u|).
     * the r gives the magnitude, rad.
     * u_vec, which is the unit point original picked, vec,
     * divided by the magnitude |u|, which is sqrt(r_sq),
     * gives it a direction (unit vector).
     */
    return vec;
}

static int cm_correction_by_comp(real * x, real * y, real * z, real * vx, real * vy, real * vz, real * mass,
                                                                mwvector rShift, mwvector vShift, real comp_mass, unsigned int compStart, unsigned int compEnd)
{
    /*
     * This function takes the table of bodies produced and zeroes the center of mass
     * and center of momentum. It then shifts the center of mass and center of momentum
     * to the expected value for its position in the orbit.
     */
    real cm_x = 0.0;
    real cm_y = 0.0;
    real cm_z = 0.0;
    real cm_vx = 0.0;
    real cm_vy = 0.0;
    real cm_vz = 0.0;
    unsigned int i = 0;
    for(i = compStart; i < compEnd; i++)
    {
        cm_x += mass[i] * x[i];
        cm_y += mass[i] * y[i];
        cm_z += mass[i] * z[i];

        cm_vx += mass[i] * vx[i];
        cm_vy += mass[i] * vy[i];
        cm_vz += mass[i] * vz[i];
    }

    cm_x = cm_x / (comp_mass);
    cm_y = cm_y / (comp_mass);
    cm_z = cm_z / (comp_mass);

    cm_vx = cm_vx / (comp_mass);
    cm_vy = cm_vy / (comp_mass);
    cm_vz = cm_vz / (comp_mass);

    for(i = compStart; i < compEnd; i++)
    {
        x[i] = x[i] - cm_x + rShift.x;
        y[i] = y[i] - cm_y + rShift.y;
        z[i] = z[i] - cm_z + rShift.z;

        vx[i] = vx[i] - cm_vx + vShift.x;
        vy[i] = vy[i] - cm_vy + vShift.y;
        vz[i] = vz[i] - cm_vz + vShift.z;
    }
    return 1;
}

void set_model_params(Dwarf* comp)
{
    /*If a model needs to compute secondary parameters based off the user inputted ones (usually mass and rscale),
    then this function computes those and updates the associated Dwarf struct with those values.*/

    switch(comp->type) {
        case NFW:
        case Cored:
        {
            /* ps is the NFW characteristic density (Navarro et al. 1997 / Binney p0).
             * p0 is only the cored isothermal central density. */
            real mass = comp->mass; 
            real rscale = comp->scaleLength;
            real r200 = mw_cbrt(mass / (vol_pcrit));//vol_pcrit = 200.0 * pcrit * PI_4_3
            real c = r200 / rscale; //halo concentration
            real term = mw_log(1.0 + c) - c / (1.0 + c);
            real ps = 200.0 * cube(c) * pcrit / (3.0 * term); //NFW characteristic density
            real p0 = 0.0; //cored isothermal central density
            real rcut = comp->rcut;
            real rdecay = 0.0;
            real pcut = 0.0;
            real delta = 0.0;
            real m_nfw_cut = 0.0;
            real const_gamma_func = 0.0;
            real psi_nfw_cut = 0.0;
            real psi_cut_cut = 0.0; 
            real mcut_pref = 0.0;
            real m_nfw_r1 = 0.0;
            real m_iso_r1 = 0.0;
            real psi_nfw_r1 = 0.0;
            real psi_iso_r1 = 0.0;

            if (rcut != 0.0) {
                rdecay = 0.3 * rcut;
                pcut = ps * inv(rcut / rscale) * inv(sqr(1.0 + rcut / rscale));
                delta = (rcut / rdecay) - (1.0 + 3.0 * (rcut / rscale)) / (1.0 + (rcut / rscale));
                m_nfw_cut = 4.0 * M_PI * ps * cube(rscale) * (mw_log((rscale + rcut) / rscale) - rcut / (rscale + rcut));
                const_gamma_func = UpperIncompleteGammaFunc(delta + 3, rcut / rdecay);
                psi_nfw_cut = 4.0 * M_PI * ps * cube(rscale) * mw_log(1.0 + rcut / rscale) * inv(rcut);
                mcut_pref = 4.0 * M_PI * pcut * mw_pow(rcut, -delta) * mw_exp(rcut / rdecay) * mw_pow(rdecay, delta + 3);
                psi_cut_cut = mcut_pref * (UpperIncompleteGammaFunc(delta + 2, rcut / rdecay) * inv(rdecay));
            }
            if(comp->type == Cored)
            {       
                real r1 = comp->r1;
                real rc = comp->rc;

                real p0_ps = (rscale + rscale * sqr(r1 / rc)) / (r1 * sqr(1.0 + r1 / rscale)); //Ratio of p0 to ps

                p0 = ps * p0_ps; //central density of the isothermal inner profile

                m_nfw_r1 = 4.0 * M_PI * ps * cube(rscale) * (mw_log((rscale + r1) / rscale) - r1 / (rscale + r1));
                m_iso_r1 = 4.0 * M_PI * p0 * sqr(rc) * (r1 - rc * mw_atan(r1 / rc));
                psi_nfw_r1 = 4.0 * M_PI * ps * cube(rscale) * mw_log(1.0 + r1 / rscale) * inv(r1);
                psi_iso_r1 = -4.0 * M_PI * p0 * sqr(rc) * (mw_log(sqr(rc) + sqr(r1)) / 2.0 + rc * mw_atan(r1 / rc) / r1);

            }

            comp->r200 = r200;
            comp->p0 = p0;
            comp->ps = ps;
            comp->rdecay = rdecay;
            comp->pcut = pcut;
            comp->delta = delta;
            comp->m_nfw_cut = m_nfw_cut;
            comp->const_gamma_func = const_gamma_func;
            comp->psi_nfw_cut = psi_nfw_cut;
            comp->psi_cut_cut = psi_cut_cut;
            comp->mcut_pref = mcut_pref;
            comp->m_nfw_r1 = m_nfw_r1;
            comp->m_iso_r1 = m_iso_r1;
            comp->psi_nfw_r1 = psi_nfw_r1;
            comp->psi_iso_r1 = psi_iso_r1;
            break;
        }
        case King:
        {
            /*NOTE: This uses mw_erf which needs further testing to determine whether there are differences between different OS.*/
            // (For king model only) For a given W0, M, r_t: calculates r0, mu, rho0, sigma, rho1, phi0.
            // Runs ODE2ndOrderSolver to find tidal to King radius ratio, gauss_quad to integrate dimensionless mass.
            real M = comp->mass;
            real W0 = comp->W0;
            real r_t = comp->scaleLength;

            real Rt = ODE2ndOrderSolver(10000, 1000, W0, 0.0, kingDimless2ndDeriv, comp, 1);
            real mu = gauss_quad(kingDimlessMass, 0.00001, Rt, comp, comp, 0.0, FALSE);

            real r0 = r_t/Rt;
            real rho0 = M/(r0*r0*r0*mu);
            
            // save these values into the Dwarf struct
            comp->phi0 = -M/r_t;
            comp->rho0 = rho0;
            comp->sigma = r0*mw_sqrt(4.0*M_PI*rho0/9.0);
            comp->rho1 = rho0/((mw_exp(W0)*mw_erf(mw_sqrt(W0))) - mw_sqrt(4.0*W0/M_PI)*(1.0 + (2.0*W0/3.0)));
            comp->r_0 = r0;
            comp->mu = mu;
            comp->r_t = r_t;

            printf("\nKing model params: W0=%lf, M=%lf smu, rt=%lf kpc, rho0=%lf ||| mu=%lf, Rt=%lf\n", W0, comp->mass, comp->r_t, comp->rho0, mu, Rt);
            break;
        }
        case Plummer:
            break;
        case General_Hernquist:
            break;
        case Einasto:
        {
            real M = comp->mass;
            real rs = comp->scaleLength; // half mass radius
            real n = comp->n; // Einasto index
            
            real d = 0.0; // dimenstionless constant that depends on n and gurantees that rs is the half mass radius  
            real h = 0.0; //scale length     
            real const_gamma_func = 0.0;       
            
            // Referenced Baes 2022
            if (n > 1.0) {                                                                                                       
                d = 3.0 * n - 1.0 / 3.0                       
                    + 8.0 / (1215.0 * n)                               
                    + 184.0 / (229635.0 * sqr(n))                               
                    + 1048.0 / (31000725.0 * cube(n))                            
                    - 17557576.0 / (1242974068875.0 * mw_pow(n, 4.0));                      
            }                   
            else {                                                
                const real a1 = -0.4977745;
                const real a2 =  2.894682; 
                const real a3 = -2.369477;
                const real a4 =  1.852409;
                d = mw_pow(inv(mw_cbrt(2.0)) + a1*n + a2*sqr(n) + a3*cube(n) + a4*mw_pow(n, 4.0), inv(n));                  
            }                                                                                                          

            real d_pow_n = mw_pow(d, n);
            comp->h = rs / d_pow_n;
            comp->d = d;
            comp->d_pow_n = d_pow_n;
            comp->const_gamma_func = GammaFunc(3.0 * n);    
            break;
        }
        default:
            break;
    }
}

static real king_rho_max(real r, real unused1, const Dwarf* comp, const Dwarf* unused_comp, mwbool unused2) 
{
    // finds the maximum of r^2*rho(r) for king profile to set the upper bound in radius sampling
    // unused1, unused_comp, unused2 are all unused, just there to match the required function input format for max_finder()
    return r * r * get_density(comp, r);
}

static inline real einasto_sampling_bound(const Dwarf* comp)
{
    /* Radius enclosing 99.9% of the Einasto mass, used as the rejection-sampling radial bound.
     * Uses the Wilson-Hilferty approximation to find the quantile of the Gamma distribution. */
    const real a = 3.0 * comp->n;
    const real z999 = 3.0902323061678135; // 99.9% quantile of the standard normal
    real t = 1.0 - 1.0 / (9.0 * a) + z999 / (3.0 * mw_sqrt(a)); 
    real x999 = a * cube(t); // 99.9% quantile of the Gamma distribution
    return comp->scaleLength * mw_pow(x999 / comp->d, comp->n);
}

real enclosed_comp_mass(const Dwarf* comp, real bound)
{
    /* Enclosed mass within a radial bound. 
     * Does not modify comp->mass  */

        real m = 0.0;
        real r = bound;
        real rs = comp->scaleLength;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
        if(comp->type == Cored)
        {
            const real r1 = comp->r1;
            const real p0 = comp->p0;
            const real rc = comp->rc;
            const real ps = comp->ps;
            const real rcut = comp->rcut;

            if (rcut != 0.0 && r > rcut)
            {                                                                                                                    
                const real pcut = comp->pcut;                                                                                   
                const real delta = comp->delta;                                                                                 
                const real rdecay = comp->rdecay;   
                const real const_gamma_func = comp->const_gamma_func;     
                const real m_nfw_r1 = comp->m_nfw_r1;
                const real m_iso_r1 = comp->m_iso_r1;
                const real m_nfw_cut = comp->m_nfw_cut;                                                                          
                m = comp->mcut_pref * (const_gamma_func - UpperIncompleteGammaFunc(delta + 3, r / rdecay)) + m_nfw_cut + m_iso_r1 - m_nfw_r1;                                           
            }                                                                                                                    
            else if (r <= r1)                                                                                                    
            {                                                                                                                    
                const real p0 = comp->p0;                                                                                       
                const real rc = comp->rc;                                                                                       
                m = 4.0 * M_PI * p0 * sqr(rc) * (r - rc * mw_atan(r / rc));                                                                                 
            }                                                                                                                    
            else                                                                                                                 
            {                                                                                                                    
                const real ps = comp->ps;                                                                                       
                const real rs = comp->scaleLength; 
                const real m_nfw_r1 = comp->m_nfw_r1;
                const real m_iso_r1 = comp->m_iso_r1;                                                                            
                m = 4.0 * M_PI * ps * cube(rs) * (mw_log(1.0 + r / rs) - r / (rs + r)) + m_iso_r1 - m_nfw_r1;                                                               
            }                                                                                                                                                     
        }
        else if(comp->type == NFW)
        {
            const real ps = comp->ps;
            const real rcut = comp->rcut;
            if (rcut != 0.0) {
                if (r > rcut)
                {
                    const real rdecay = comp->rdecay;
                    const real delta = comp->delta;
                    const real pcut = comp->pcut;
                    const real const_gamma_func = comp->const_gamma_func;
                    const real m_nfw_cut = comp->m_nfw_cut;
                    m = comp->mcut_pref * (const_gamma_func - UpperIncompleteGammaFunc(delta + 3, r / rdecay)) +  m_nfw_cut;
                }
                else
                {
                    m = 4.0 * M_PI * ps * cube(rs) * (mw_log((rs + r) / rs) - r / (rs + r));
                }
            }
            else
            {
                m = 4.0 * M_PI * ps * cube(rs) * (mw_log((rs + r) / rs) - r / (rs + r));
            }
        }
        else if (comp->type == Plummer)
        {
            const real a = comp->scaleLength;
            const real M = comp->mass;
            m = M * cube(r) * mw_pow(sqr(r) + sqr(a), -3.0/2.0);
        }
        else if (comp->type == General_Hernquist)
        {
            const real a = comp->scaleLength;
            const real M = comp->mass;
            m = M * sqr(r) / sqr(r + a);
        }
        else if (comp->type == King)
        {   
            // No analytical solution so taking the derivative numerically
            m = -sqr(r) * first_derivative(get_potential, r, comp);
        }
        else if (comp->type == Einasto)
        {
            const real M = comp->mass;
            const real rs = comp->scaleLength;
            const real n = comp->n;
            const real d = comp->d;
            const real const_gamma_func = comp->const_gamma_func;
            
            real s = comp->d_pow_n * r / rs;
            real s_term = mw_pow(s, inv(n));
            m = M * (1 - (UpperIncompleteGammaFunc(3.0 * n, s_term) / const_gamma_func));
        }
#pragma GCC diagnostic pop
    return m;
}

/*      DWARF GENERATION        */
int nbGenerateMixedDwarfCore(lua_State* luaSt, dsfmt_t* prng, unsigned int nbody, unsigned int nbody_baryon,
                                     Dwarf* comp1,  Dwarf* comp2,
                                    mwbool __attribute__((unused)) ignore, mwvector rShift, mwvector vShift,
                                    real sampling_bound1, real sampling_bound2)
{
    /* generatePlummer: generate Plummer model initial conditions for test
    * runs, scaled to units such that M = -4E = G = 1 (Henon, Heggie,
    * etc).    See Aarseth, SJ, Henon, M, & Wielen, R (1974) Astr & Ap, 37,
    * 183.
    */
        unsigned int i = 0;
        unsigned int nbody_dark = nbody - nbody_baryon;
        int table = 0;
        Body b = EMPTY_BODY;
        real r = 0.0, v = 0.0;

        // Check to make sure that if mass is 0 for a component, the number of bodies is also 0 for that component and vice versa
        if ((comp2->mass == 0 && nbody_dark != 0) || (nbody_dark == 0 && comp2->mass != 0)) {
            luaL_error(luaSt, "Mass and number of bodies for comp2 are not consistent.");
        }

        if ((comp1->mass == 0 && nbody_baryon != 0) || (nbody_baryon == 0 && comp1->mass != 0)) {
            luaL_error(luaSt, "Mass and number of bodies for comp1 are not consistent.");
        }

        real * x  = mwCalloc(nbody, sizeof(real));
        real * y  = mwCalloc(nbody, sizeof(real));
        real * z  = mwCalloc(nbody, sizeof(real));
        real * vx = mwCalloc(nbody, sizeof(real));
        real * vy = mwCalloc(nbody, sizeof(real));
        real * vz = mwCalloc(nbody, sizeof(real));
        real * masses = mwCalloc(nbody, sizeof(real));

 
        mwvector vec = ZERO_VECTOR;


        real rscale_l = comp1->scaleLength; //comp1[1]; /*scale radius of the light component*/
        real rscale_d = comp2->scaleLength; //comp2[1]; /*scale radius of the dark component*/
        real bound1 = sampling_bound1;
        real bound2 = sampling_bound2;
        
        // If bound is not manually set, calculate the default bound based on the model type 
        if (bound1 == 0.0) {
            switch(comp1->type)
            {
                case Plummer:
                    /* 99.9% mass radius: r/a = sqrt(0.999^(2/3) / (1 - 0.999^(2/3))) */
                    bound1 = 38.71369177075227 * rscale_l;
                    break;
                case NFW:
                    if (comp1->rcut != 0.0) {
                        /* pcut * exp(-(r-rcut)/rdecay) = 1e-7 * ps */
                        bound1 = comp1->rcut - mw_log(1.0e-7 * comp1->ps / comp1->pcut) * comp1->rdecay;
                    }
                    else {
                        bound1 = 5.0 * comp1->r200;
                    }
                    break;
                case General_Hernquist:
                    /* 99% mass radius: r/a = sqrt(0.99) / (1 - sqrt(0.99)) */
                    bound1 = 198.49874371066198 * rscale_l;
                    break;
                case Cored:
                    if (comp1->rcut != 0.0) {
                        /* pcut * exp(-(r-rcut)/rdecay) = 1e-7 * ps */
                        bound1 = comp1->rcut - mw_log(1.0e-7 * comp1->ps / comp1->pcut) * comp1->rdecay;
                    }
                    else {
                        bound1 = 5.0 * comp1->r200;
                    }
                    break;
                case King:
                    bound1 = comp1->r_t; // no mass past King model tidal radius
                    // Current version will not properly assign velocities for a two component model where at least one is King model.
                    if (nbody_baryon > 0 && nbody_dark > 0) {
                        luaL_error(luaSt, "Current version does not support two component models with King profile.");
                    }
                    break;
                case Einasto:
                    bound1 = einasto_sampling_bound(comp1);
                    break;
                case InvalidDwarf:
                    break;
                default:
                    /* Set unused value to make compiler happy */
                    bound1 = 0.0;
                    break;
            }
        }

        // If bound is not manually set, calculate the default bound based on the model type 
        if (bound2 == 0.0) {
            switch(comp2->type)
            {
                case Plummer:
                    /* 99.9% mass radius: r/a = sqrt(0.999^(2/3) / (1 - 0.999^(2/3))) */
                    bound2 = 38.71369177075227 * rscale_d;
                    break;
                case NFW:
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wfloat-equal"
                    if (comp2->rcut != 0.0) {
    #pragma GCC diagnostic pop
                        /* pcut * exp(-(r-rcut)/rdecay) = 1e-7 * ps */
                        bound2 = comp2->rcut - mw_log(1.0e-7 * comp2->ps / comp2->pcut) * comp2->rdecay;
                    }
                    else {
                        bound2 = 5.0 * comp2->r200;
                    }
                    break;
                case General_Hernquist:
                    /* 99% mass radius: r/a = sqrt(0.99) / (1 - sqrt(0.99)) */
                    bound2 = 198.49874371066198 * rscale_d;
                    break;
                case Cored:
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wfloat-equal"
                    if (comp2->rcut != 0.0) {
    #pragma GCC diagnostic pop
                        /* pcut * exp(-(r-rcut)/rdecay) = 1e-7 * ps */
                        bound2 = comp2->rcut - mw_log(1.0e-7 * comp2->ps / comp2->pcut) * comp2->rdecay;
                    }
                    else {
                        bound2 = 5.0 * comp2->r200;
                    }
                    break;
                case King:
                    bound2 = comp2->r_t; // no mass past King model tidal radius
                    // Current version will not properly assign velocities for a two component model where at least one is King model.
                    if (nbody_baryon > 0 && nbody_dark > 0) {
                        luaL_error(luaSt, "Current version does not support two component models with King profile.");
                    }
                    break;
                case Einasto:
                    bound2 = einasto_sampling_bound(comp2);
                    break;
                case InvalidDwarf:
                    break;
                default:
                    /* Set unused value to make compiler happy */
                    bound2 = 0.0;
                    break;
            }
        }

        /* Particle masses use enclosed mass within the sampling bound; comp->mass is left unchanged. */
        real mass_l   = enclosed_comp_mass(comp1, bound1);
        real mass_d   = enclosed_comp_mass(comp2, bound2);
        real dwarf_mass __attribute__((unused)) = mass_l + mass_d;


    //---------------------------------------------------------------------------------------------------
        real mass_light_particle = 0.0;
        real mass_dark_particle = 0.0;

        if (nbody_baryon == 0) {
            mass_light_particle = 0;
        } else {
            mass_light_particle = mass_l / ((real) nbody_baryon);
        }
        if (nbody_dark == 0) {
            mass_dark_particle = 0;
        } else {
            mass_dark_particle = mass_d / ((real) nbody_dark);
        }
    //----------------------------------------------------------------------------------------------------

        
        /* dark matter type is TRUE or 1. Light matter type is False, or 0*/
        mwbool isdark = TRUE;
        mwbool islight = FALSE;


        /*finding the max of the individual components*/
        real rho_max_light = 0.0, rho_max_dark = 0.0;

        switch(comp1->type) //these are the analytic equations for the radius where r^2rho is max;
        {
            case Plummer:
                rho_max_light = mw_sqrt(2.0 / 3.0) * rscale_l;
                rho_max_light = sqr(rho_max_light) * get_density(comp1, rho_max_light);
                break;
            case NFW:
                rho_max_light = rscale_l;
                rho_max_light = sqr(rho_max_light) * get_density(comp1, rho_max_light);
                break;
            case General_Hernquist:
                rho_max_light = rscale_l / 2.0;
                rho_max_light = sqr(rho_max_light) * get_density(comp1, rho_max_light);
                break;
            case Cored:
                rho_max_light = (rscale_l > comp1->r1) ? rscale_l : comp1->r1;
                rho_max_light = sqr(rho_max_light) * get_density(comp1, rho_max_light);
                break;
            case King:
                rho_max_light = max_finder(king_rho_max, 0.0, comp1, comp1, FALSE, 0.0, 0.5*comp1->r_t, comp1->r_t, 50, 1.0e-4);
                break;
            case Einasto:
                rho_max_light = rscale_l * mw_pow(2.0 * comp1->n / comp1->d, comp1->n);
                rho_max_light = sqr(rho_max_light) * get_density(comp1, rho_max_light);
                break;
            case InvalidDwarf:
                break;
             default:
                /* Set unused value to make compiler happy */
                rho_max_light = 0.0;
                break;
        }

        switch(comp2->type) //these are the analytic equations for the radius where r^2rho is max;
        {
            case Plummer:
                rho_max_dark = mw_sqrt(2.0 / 3.0) * rscale_d;
                rho_max_dark = sqr(rho_max_dark) * get_density(comp2, rho_max_dark);
                break;
            case NFW:
                rho_max_dark = rscale_d;
                rho_max_dark = sqr(rho_max_dark) * get_density(comp2, rho_max_dark);
                break;
            case General_Hernquist:
                rho_max_dark = rscale_d / 2.0;
                rho_max_dark = sqr(rho_max_dark) * get_density(comp2, rho_max_dark);
                break;
            case Cored:
                rho_max_dark = (rscale_d > comp2->r1) ? rscale_d : comp2->r1;
                rho_max_dark = sqr(rho_max_dark) * get_density(comp2, rho_max_dark);
                break;
            case King:
                rho_max_dark = max_finder(king_rho_max, 0.0, comp2, comp2, TRUE, 0.0, 0.5*comp2->r_t, comp2->r_t, 50, 1.0e-4);
                break;
            case Einasto:
                rho_max_dark = rscale_d * mw_pow(2.0 * comp2->n / comp2->d, comp2->n);
                rho_max_dark = sqr(rho_max_dark) * get_density(comp2, rho_max_dark);
                break;
            case InvalidDwarf:
                break;
             default:
                /* Set unused value to make compiler happy */
                rho_max_dark = 0.0;
                break;
        }

        /*initializing particles:*/
        memset(&b, 0, sizeof(b));
        lua_createtable(luaSt, nbody, 0);
        table = lua_gettop(luaSt);
        int counter = 0;


        /*getting the radii and velocities for the bodies*/
        for (i = 0; i < nbody; i++)
        {
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
            if (mw_unlikely(nbody >= 1000u && i == (nbody * 4u) / 5u))
            {
                nbGpuPreinitAsyncStart();
            }
#endif
            counter = 0;
            do
            {

                if(i < nbody_baryon)
                {
                    r = r_mag(prng, comp1, rho_max_light, bound1);
                    masses[i] = mass_light_particle;
                }
                else if(i >= nbody_baryon)
                {
                    r = r_mag(prng, comp2, rho_max_dark, bound2);
                    masses[i] = mass_dark_particle;
                }
                /*to ensure that r is finite and nonzero*/
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
                if(isinf(r) == FALSE && r != 0.0 && isnan(r) == FALSE)
                {
#pragma GCC diagnostic pop
                  break;
                }
                if(counter > 1000)
                {
                    exit(-1);
                }
                else
                {
                    counter++;
                }

            }while (1);
            counter = 0;
            do
            {
                if(i < nbody_baryon)
                {
                    mwbool isDark = FALSE;
                    v = vel_mag(r, comp1, comp2, isDark, prng);
                }
                else if(i >= nbody_baryon)
                {
                    mwbool isDark = TRUE;
                    v = vel_mag(r, comp1, comp2, isDark, prng);
                }
                /*to ensure that v is finite and nonzero*/
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
                if(isinf(v) == FALSE && v != 0.0 && isnan(v) == FALSE)
                {
#pragma GCC diagnostic pop
                  break;
                }

                if(counter > 1000)
                {
                    exit(-1);
                }
                else
                {
                    counter++;
                }

            }while (1);
            vec = get_components(prng, v);
            vx[i] = vec.x;
            vy[i] = vec.y;
            vz[i] = vec.z;
            vec = get_components(prng, r);
            x[i] = vec.x;
            y[i] = vec.y;
            z[i] = vec.z;
        }


        /* getting the center of mass and momentum correction */
        cm_correction_by_comp(x, y, z, vx, vy, vz, masses, rShift, vShift, mass_l, 0, nbody_baryon); //corrects light component
        cm_correction_by_comp(x, y, z, vx, vy, vz, masses, rShift, vShift, mass_d, nbody_baryon, nbody); //corrects dark component
        //cm_correction(x, y, z, vx, vy, vz, masses, rShift, vShift, dwarf_mass, nbody);

        /* pushing the bodies */
        for (i = 0; i < nbody; i++)
        {
            b.bodynode.id   = i + 1;
            if(i < nbody_baryon)
            {
                b.bodynode.type = BODY(islight);
            }
            else if(i >= nbody_baryon)
            {
                b.bodynode.type = BODY(isdark);
            }

            b.bodynode.mass = masses[i];
            /*this actually gets the position and velocity vectors and pushes table of bodies*/
            /*They are meant to give the dwarf an initial position and vel*/
            /* you have to work for your bodynode */
            b.bodynode.pos.x = x[i];
            b.bodynode.pos.y = y[i];
            b.bodynode.pos.z = z[i];

            b.vel.x = vx[i];
            b.vel.y = vy[i];
            b.vel.z = vz[i];

            assert(nbPositionValid(b.bodynode.pos));
            pushBody(luaSt, &b);
            lua_rawseti(luaSt, table, i + 1);
        }

        /* go now and be free!*/
        free(x);
        free(y);
        free(z);
        free(vx);
        free(vy);
        free(vz);
        free(masses);

        return 1;

}

int nbGenerateMixedDwarf(lua_State* luaSt)
{
        static dsfmt_t* prng;
        static const mwvector* position = NULL;
        static const mwvector* velocity = NULL;
        static mwbool ignore;
        static real nbodyf = 0.0;
        static real nbody_baryonf = -1.0;
        static Dwarf* comp1 = NULL;
        static Dwarf* comp2 = NULL;
        static real samplingBounds[2] = {0.0, 0.0};
        static const MWNamedArg argTable[] =
        {
            { "nbody",                LUA_TNUMBER,     NULL,                    TRUE,    &nbodyf,            1 },
            { "nbody_baryon",         LUA_TNUMBER,     NULL,                    FALSE,   &nbody_baryonf,     1 },
            { "comp1",                LUA_TUSERDATA,   DWARF_TYPE,              TRUE,    &comp1,             1 },
            { "comp2",                LUA_TUSERDATA,   DWARF_TYPE,              TRUE,    &comp2,             1 },
            { "position",             LUA_TUSERDATA,   MWVECTOR_TYPE,           TRUE,    &position,          1 },
            { "velocity",             LUA_TUSERDATA,   MWVECTOR_TYPE,           TRUE,    &velocity,          1 },
            { "ignore",               LUA_TBOOLEAN,    NULL,                    FALSE,   &ignore,            1 },
            { "prng",                 LUA_TUSERDATA,   DSFMT_TYPE,              TRUE,    &prng,              1 },
            { "samplingBounds",       LUA_TTABLE,      REAL_TYPE,               FALSE,   samplingBounds,     2 },
            END_MW_NAMED_ARG

        };

        if (lua_gettop(luaSt) != 1)
            return luaL_argerror(luaSt, 1, "Expected 1 arguments");

        /* Reset samplingBounds to default dynamic values if omitted. */
        samplingBounds[0] = 0.0;
        samplingBounds[1] = 0.0;
        handleNamedArgumentTable(luaSt, argTable, 1);

        if (nbody_baryonf < 0){
            nbody_baryonf = nbodyf / 2;
        }

        return nbGenerateMixedDwarfCore(luaSt, prng, (unsigned int) nbodyf, (unsigned int) nbody_baryonf, comp1, comp2, ignore,
                                                                 *position, *velocity,
                                                                 samplingBounds[0], samplingBounds[1]);
}


void registerGenerateMixedDwarf(lua_State* luaSt)
{
    lua_register(luaSt, "generatemixeddwarf", nbGenerateMixedDwarf);
}


// As this code runs, know that it is running on the rotting corpses of a thousand bugs.