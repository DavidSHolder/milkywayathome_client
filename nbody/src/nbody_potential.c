/*
 * Copyright (c) 2010, 2011 Matthew Arsenault
 * Copyright (c) 2010, 2011 Rensselaer Polytechnic Institute.
 * Copyright (c) 2016-2018 Siddhartha Shelton
 * Copyright (c) 2018 Eric Mendelsohn
 * This file is part of Milkway@Home.
 *
 * Milkyway@Home is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * Milkyway@Home is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with Milkyway@Home.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "nbody_priv.h"
#include "nbody_potential.h"
#include "nbody_potential_types.h"
#include "nbody_grav.h"
#include "milkyway_util.h"
#include "nbody_caustic.h"
#include "nbody_bessel.h"
#include <stdint.h>

#if DOUBLEPREC && (defined(__AVX2__) || (defined(__GNUC__) && defined(__x86_64__)))
  #define NB_HAVE_EXT_AVX2 1
  #include <immintrin.h>
  #if defined(__GNUC__) && !defined(__AVX2__)
    #define NB_EXT_AVX2_ENTRY  static __attribute__((noinline, target("avx2,no-fma")))
    #define NB_EXT_AVX2_INLINE static inline __attribute__((always_inline, target("avx2,no-fma")))
  #else
    #define NB_EXT_AVX2_ENTRY  static inline
    #define NB_EXT_AVX2_INLINE static inline
  #endif
#endif

#ifdef __GNUC__
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

/*Methods to be called by potentials*/

static const real pi = 3.1415926535;

static inline real lnfact(int n)
{
     int counter;
     real result = 0.0;
     if (n > 0)
     {
          for (counter = n; counter >= 1; counter--)
          {
               result += mw_log((real) counter);
          }
     }
     /*mw_printf("ln(%u!) = %.15f \n",n,result);*/
     return result;
}

static inline real binom(int n, int k)
{
    return mw_exp(lnfact(n)-lnfact(k)-lnfact(n-k));
}

static inline real leg_pol(real x, int l)
{
    real sum = 0.0;
    for (int m = 0; m < mw_floor(l/2)+1; m++)
    {
        sum += mw_pow(-1, m)*mw_pow(x, l-2*m)/mw_pow(2,l)*binom(l,m)*binom(2*(l-m),l);
    }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
    if (x == 0.0)
    {
        if (l*1.0/2.0 == mw_ceil(l*1.0/2.0))
        {
#pragma GCC diagnostic pop
            sum = mw_pow(-1,l/2)*mw_exp(lnfact(l)-2*lnfact(l/2) - l*mw_log(2));
        }
        else
        {
            sum = 0.0;
        }
    }
    /*mw_printf("P(%.15f, %u) = %.15f \n",x,l,sum);*/
    return sum;
}

static inline real leg_pol_derv(real x, int l)
{
    real sum = 0.0;
    for (int m = 0; m < mw_floor((l-1)/2)+1; m++)
    {
        sum += mw_pow(-1, m)*mw_pow(x, l - 2*m - 1)/mw_pow(2,l)*binom(l,m)*binom(2*(l-m),l)*(l - 2*m);
    }
    /*mw_printf("P'(%.15f, %u) = %.15f \n",x,l,sum);*/
    return sum;
}

static inline real lower_gamma(int n, real x)
{
    real sum = 0;
    for (int k = 0; k < n; k++)
    {
       sum += mw_pow(x,k)/mw_exp(lnfact(k));
    }
    /*mw_printf("g(%u, %.15f) = %.15f \n",n,x,mw_exp(lnfact(n-1))*(1-mw_exp(-x)*sum));*/
    return mw_exp(lnfact(n-1))*(1-mw_exp(-x)*sum);
}

static inline real GenExpIntegral(int n, real x) /*Optimized for convergence at n=1,x=0.5*/
{
    return mw_exp(-x)/(x + n/(1+1/(x + (n+1)/(1 + 2/(x + (n+2)/(1 + 3/(x + (n+3)/(1 + 4/(x + (n+4)/(1 + 5/(x + (n+5)/(1 + 6/(x + (n+6)/(1 + 7/(x + (n+7)/(1 + 8/(x + (n+8)/(1 + 9/(x + (n+9)/11)))))))))))))))))));
}

static inline real RExpIntegrand (real k, real R, real Rd, real z, real zd)
{
    real val = k*mw_cos(k*z)*(aExp(k,R,Rd)*besselK1(k*R) - bExp(k,R,Rd)*besselI1(k*R))/(sqr(zd*k) + 1);
    //mw_printf("RExp(%.15f,%.15f,%.15f,%.15f,%.15f) = %.15f\n",k,R,Rd,z,zd,val);
    return val;
}

static inline real ZExpIntegrand (real k, real R, real Rd, real z, real zd)
{
    real val = k*mw_sin(k*z)*(aExp(k,R,Rd)*besselK0(k*R) + bExp(k,R,Rd)*besselI0(k*R))/(sqr(zd*k) + 1);
    //mw_printf("ZExp = %.15f\n",val);
    return val;
}

static inline real RSechIntegrand (real k, real R, real Rd, real z, real zd)
{
    real val = sqr(k)*zd/mw_sinh(pi*k*zd/2.0)*mw_cos(k*z)*(aExp(k,R,Rd)*besselK1(k*R) - bExp(k,R,Rd)*besselI1(k*R));
    //mw_printf("RSech(%.15f,%.15f,%.15f,%.15f,%.15f) = %.15f\n",k,R,Rd,z,zd,val);
    return val;
}

static inline real ZSechIntegrand (real k, real R, real Rd, real z, real zd)
{
    real val = sqr(k)*zd/mw_sinh(pi*k*zd/2.0)*mw_sin(k*z)*(aExp(k,R,Rd)*besselK0(k*R) + bExp(k,R,Rd)*besselI0(k*R));
    //mw_printf("ZSech = %.15f\n",val);
    return val;
}

/*LMC potentials*/

static inline mwvector pointLmcAccel (const mwvector pos, const mwvector pos1, const real mass)
{
    mwvector v = mw_subv(pos1, pos);
    real dist = mw_distv(pos, pos1);
    real tmp = mass/mw_pow(dist,3.0);
    mw_incmulvs(v, tmp);
    return v;
}

static inline mwvector plummerLmcAccel(const mwvector pos, const mwvector pos1, const real mass, const real scale)
{
    mwvector v = mw_subv(pos1, pos);
    real dist = mw_distv(pos, pos1);
    real tmp = mw_sqrt(sqr(scale) + sqr(dist));
    mw_incmulvs(v, mass/mw_pow(tmp,3.0));
    return v;
}

static inline mwvector hernquistLmcAccel(const mwvector pos, const mwvector pos1, const real mass, const real scale)
{
    mwvector v = mw_subv(pos1, pos);
    real dist = mw_distv(pos, pos1);
    real tmp = sqr(scale + dist);
    mw_incmulvs(v, mass/(tmp*dist));
    return v;
}

static inline mwvector cutoffhernquistLmcAccel(const mwvector pos, const mwvector pos1, const real mass, const real scale, const real scale2) /* Hwang et al. 2013 */
{
    mwvector v = mw_subv(pos1, pos);
    real dist = mw_distv(pos, pos1);

    if (dist <= scale2)
    {
        real tmp = sqr(scale + dist);
        mw_incmulvs(v, mass/(tmp*dist));
    }
    else
    {
	real scale2_sq = sqr(scale2);
	real tmp1 = (mass*scale2_sq)/sqr(scale + scale2);
	real tmp2 = (mass*scale*scale2_sq)/mw_pow((scale + scale2), 3.0);
	real tmp3 = mw_exp(-2.0*dist/scale2) - mw_exp(-2.0);
	real tmp4 = mw_pow(dist, -3.0);

	mw_incmulvs(v, tmp4*(tmp1 - (tmp2*tmp3)));
    }

    return v;
}


/*spherical bulge potentials*/

static inline mwvector hernquistSphericalAccel(const Spherical* sph, mwvector pos, real r)
{
    const real tmp = sph->scale + r;

    return mw_mulvs(pos, -sph->mass / (r * sqr(tmp)));
}

static inline mwvector plummerSphericalAccel(const Spherical* sph, mwvector pos, real r)
{
    const real tmp = mw_sqrt(sqr(sph->scale) + sqr(r));

    return mw_mulvs(pos, -sph->mass / mw_pow(tmp,3.0));
}

/* Disk Potentials */

static inline mwvector miyamotoNagaiDiskAccel(const Disk* disk, mwvector pos, real r)
{
    mwvector acc = ZERO_VECTOR;
    const real a   = disk->scaleLength;
    const real b   = disk->scaleHeight;
    const real zp  = mw_sqrt(sqr(Z(pos)) + sqr(b));
    const real azp = a + zp;

    const real rp  = sqr(X(pos)) + sqr(Y(pos)) + sqr(azp);
    const real rth = mw_pow(rp,1.5);  /* rp ^ (3/2) */

    X(acc) = -disk->mass * X(pos) / rth;
    Y(acc) = -disk->mass * Y(pos) / rth;
    Z(acc) = -disk->mass * Z(pos) * azp / (zp * rth);

    //mw_printf("Acceleration[AX,AY,AZ] = [%.15f,%.15f,%.15f]\n",X(acc),Y(acc),Z(acc));
    
    /*mw_printf("disk x acc: %.15f\n", X(acc));
    mw_printf("disk y acc: %.15f\n", Y(acc));
    mw_printf("disk z acc: %.15f\n", Z(acc));*/
    return acc;
}

/*WARNING: This potential uses incomplete gamma functions and the generalized exponential integral function. This potential will take longer than other potentials to run.*/
static mwvector freemanDiskAccel(const Disk* disk, mwvector pos, real r)     /*From Freeman 1970*/
{
    mwvector acc = ZERO_VECTOR;
    /*Reset acc vector*/
    X(acc) = 0.0;
    Y(acc) = 0.0;
    Z(acc) = 0.0;

    const mwvector r_hat = mw_mulvs(pos, 1.0/r);
    const real r_proj = mw_sqrt(sqr(X(pos)) + sqr(Y(pos)));

    mwvector theta_hat = ZERO_VECTOR;
    X(theta_hat) = X(pos)*Z(pos)/r/r_proj;
    Y(theta_hat) = Y(pos)*Z(pos)/r/r_proj;
    Z(theta_hat) = -r_proj/r;

    const real scl = disk->scaleLength;
    const real M = disk->mass;
    const real costheta = Z(pos)/r;
    const real sintheta = r_proj/r;

    real r_f = 0.0;
    real theta_f = 0.0;
    real a_r = 0.0;
    real b_r = 0.0;
    real p0 = 0.0;
    real pcos = 0.0;

    for (int l = 0; l < 5; l++) /*Only even terms add, so counter is multiplied by 2*/
    {
        if (l>0)
        {
            a_r = GenExpIntegral(2*l,r/scl);
        }
        else
        {
            a_r = 0.0;
        }
        b_r = mw_pow(scl/r,2*l+2)*lower_gamma(2*l+2,r/scl);
        p0 = leg_pol(0,2*l);
        pcos = leg_pol(costheta,2*l);
        r_f += p0*pcos*(2*l*a_r - (2*l+1)*b_r);

        if (l > 0)
        {
            theta_f -= p0*(a_r+b_r)*sintheta*leg_pol_derv(costheta,2*l);
        }
    }

    mwvector r_comp = mw_mulvs(r_hat, r_f*M/sqr(scl));
    mwvector theta_comp = mw_mulvs(theta_hat, theta_f*M/sqr(scl));

    X(acc) = X(r_comp) + X(theta_comp);
    Y(acc) = Y(r_comp) + Y(theta_comp);
    Z(acc) = Z(r_comp) + Z(theta_comp);

    //if (r_f > 0)
    //{
    //    mw_printf("ERROR: Repulsive acceleration!\n");
    //    mw_printf("r_magnitude = %.15f\n",r_f*M/sqr(scl));
    //    mw_printf("[X,Y,Z] = [%.15f,%.15f,%.15f]\n",X(pos),Y(pos),Z(pos));
    //    mw_printf("Acceleration = %.15f \n",mw_absv(acc));
    //}

    return acc;
}

/*WARNING: This potential can take a while to integrate if any part of the orbit extends past 100 times the scaleLength*/
static mwvector doubleExponentialDiskAccel(const Disk* disk, mwvector pos, real r)
{
    //mw_printf("Calculating Acceleration\n");
    //mw_printf("[X,Y,Z] = [%.15f,%.15f,%.15f]\n",X(pos),Y(pos),Z(pos));
    mwvector acc = ZERO_VECTOR;

    const real R = mw_sqrt(sqr(X(pos)) + sqr(Y(pos)));
    mwvector R_hat = ZERO_VECTOR;
    X(R_hat) = X(pos) / R;
    Y(R_hat) = Y(pos) / R;
    Z(R_hat) = 0.0;

    mwvector Z_hat = ZERO_VECTOR;
    X(Z_hat) = 0.0;
    Y(Z_hat) = 0.0;
    Z(Z_hat) = Z(pos) / mw_abs(Z(pos));

    const real Rd = disk->scaleLength;
    const real zd = disk->scaleHeight;
    const real M = disk->mass;
    const real z = Z(pos);
    const real h = 0.001;

    const real a = 1.0 / Rd;
    const real b = 1.0 / zd;
    
    real R_piece = 0.0;
    real z_piece = 0.0;

    real j0_zero;
    real psi_in_0;
    real psi_0;
    real psi_prime_0;
    real j0_x;
    real j0_w;
    real fun_0;

    real j1_zero;
    real psi_in_1;
    real psi_1;
    real psi_prime_1;
    real j1_x;
    real j1_w;
    real fun_1;

    for (int n = 0; n < 150; n+=1)    // Hidenori Ogata's Numerical Integration Formula Based on the Bessel Functions
    {
        j0_zero = besselJ0_zero(n)/pi;
        j1_zero = besselJ1_zero(n)/pi;
        psi_in_0 = h * j0_zero;
        psi_in_1 = h * j1_zero;
        psi_0 = psi_in_0 * mw_sinh(pi / 2.0 * mw_sinh(psi_in_0)) / mw_cosh(pi / 2.0 * mw_sinh(psi_in_0));
        psi_1 = psi_in_1 * mw_sinh(pi / 2.0 * mw_sinh(psi_in_1)) / mw_cosh(pi / 2.0 * mw_sinh(psi_in_1));
        psi_prime_0 = (mw_sinh(pi * mw_sinh(psi_in_0)) + pi * psi_in_0 * mw_cosh(psi_in_0)) / (mw_cosh(pi * mw_sinh(psi_in_0)) + 1.0);
        psi_prime_1 = (mw_sinh(pi * mw_sinh(psi_in_1)) + pi * psi_in_1 * mw_cosh(psi_in_1)) / (mw_cosh(pi * mw_sinh(psi_in_1)) + 1.0);
        j0_x = pi / h * psi_0;
        j1_x = pi / h * psi_1;

        j0_w = 2.0 / (pi * j0_zero * mw_pow(besselJ1(pi * j0_zero), 2)) * besselJ0(j0_x) * psi_prime_0;
        j1_w = 2.0 / (pi * j1_zero * mw_pow(besselJ2(pi * j1_zero),2)) * besselJ1(j1_x) * psi_prime_1;

        fun_1 = j1_x * mw_pow(mw_pow(a,2.0) + mw_pow(j1_x / R, 2.0), -1.5) * (b * mw_exp(-j1_x / R * mw_abs(z)) - j1_x / R * mw_exp(-b * mw_abs(z))) / (mw_pow(b, 2.0) - mw_pow(j1_x / R, 2.0));
        fun_0 = mw_pow(mw_pow(a, 2.0) + mw_pow(j0_x / R, 2.0), -1.5) * j0_x / R * (mw_exp(-j0_x / R * mw_abs(z)) - mw_exp(-b * mw_abs(z))) / (mw_pow(b, 2.0) - mw_pow(j0_x / R, 2.0));

        real z_pieceAdd = (4.0 * pi * a * b / R) * fun_0 * j0_w;
        real R_pieceAdd = (4.0 * pi * a / mw_pow(R, 2.0)) * fun_1 * j1_w;
        
        z_piece += z_pieceAdd;
        R_piece += R_pieceAdd;
    }

    mwvector R_comp = mw_mulvs(R_hat, -M * mw_pow(a,2) * b / 4 / pi * R_piece);
    mwvector Z_comp = mw_mulvs(Z_hat, -M * mw_pow(a, 2) * b / 4 / pi * z_piece);

    X(acc) = X(R_comp) + X(Z_comp);
    Y(acc) = Y(R_comp) + Y(Z_comp);
    Z(acc) = Z(R_comp) + Z(Z_comp);

    real magnitude __attribute__((unused)) = mw_sqrt(sqr(X(acc))+sqr(Y(acc))+sqr(Z(acc)));
    //mw_printf("Acceleration[AX,AY,AZ] = [%.15f,%.15f,%.15f]   Magnitude = %.15f\n",X(acc),Y(acc),Z(acc),magnitude);
    return acc;
}

/*WARNING: This potential can take a while to integrate if any part of the orbit extends past 100 times the scaleLength*/
static inline mwvector sech2ExponentialDiskAccel(const Disk* disk, mwvector pos, real r)
{
    //mw_printf("Calculating Acceleration\n");
    //mw_printf("[X,Y,Z] = [%.15f,%.15f,%.15f]\n",X(pos),Y(pos),Z(pos));
    mwvector acc = ZERO_VECTOR;

    const real R = mw_sqrt(sqr(X(pos)) + sqr(Y(pos)));
    mwvector R_hat = ZERO_VECTOR;
    X(R_hat) = X(pos)/R;
    Y(R_hat) = Y(pos)/R;
    Z(R_hat) = 0.0;

    mwvector Z_hat = ZERO_VECTOR;
    X(Z_hat) = 0.0;
    Y(Z_hat) = 0.0;
    Z(Z_hat) = 1.0;

    const real Rd = disk->scaleLength;
    const real zd = disk->scaleHeight;
    const real M = disk->mass;
    const real z = Z(pos);

    const int n = 15;
    const real a = 0.0;
    const real b = 60.0/R;
    real integralR = 0.0;
    real integralZ = 0.0;
    const real weight[] = {0.236927,0.478629,0.568889,0.478629,0.236927};
    const real point[] = {-0.90618,-0.538469,0.0,0.538469,0.90618};
    const real h = (b-a)/(n*1.0);

    for (int k = 0; k < n; k++)     /*Five-point Gaussian Quadrature*/
    {
        real Rpiece = 0.0;
        real Zpiece = 0.0;
        real k_val = 0.0;
        for (int j = 0; j < 5; j++)
        {
            k_val = h*point[j]/2 + a+(k*1.0+0.5)*h;
            Rpiece = Rpiece + h*weight[j]*RSechIntegrand(k_val,R,Rd,z,zd)/2.0;
            Zpiece = Zpiece + h*weight[j]*ZSechIntegrand(k_val,R,Rd,z,zd)/2.0;
        }
        integralR  = integralR + Rpiece;
        integralZ  = integralZ + Zpiece;
    }

    mwvector R_comp = mw_mulvs(R_hat, -1.0*M*integralR);
    mwvector Z_comp = mw_mulvs(Z_hat, -1.0*M*integralZ);

    X(acc) = X(R_comp) + X(Z_comp);
    Y(acc) = Y(R_comp) + Y(Z_comp);
    Z(acc) = Z(R_comp) + Z(Z_comp);

    //real magnitude = mw_sqrt(sqr(X(acc))+sqr(Y(acc))+sqr(Z(acc)));

    //mw_printf("Acceleration[AX,AY,AZ] = [%.15f,%.15f,%.15f]   Magnitude = %.15f\n",X(acc),Y(acc),Z(acc),magnitude);

    return acc;
}

//Softened needle bar potential
static inline mwvector orbitingBarAccel(const Disk* disk, mwvector pos, real r, real time)
{
    real amp = disk->mass;
    real a = disk->scaleLength;
    real b = 1.4;//Triaxial softening length
    real c = 1;//Prolate softening length
    
    real curAngle = (disk->patternSpeed * time * -1)+disk->startAngle;
    //first rotate pos curAngle * -1 radians to emulate the current angle of the bar
    real Radi = mw_sqrt(pos.x*pos.x+pos.y*pos.y);
    real Phi = mw_atan(pos.y/pos.x);
    Phi -= curAngle;
    if(pos.x < 0){
        Radi = Radi * -1;
    }
    real x = Radi*cos(Phi);
    real y = Radi*sin(Phi); 
    real z = pos.z;

    //calculate force in accordance with the galpy implementation
    real zc = mw_sqrt(sqr(c) + sqr(z));
    real bzc = b + zc;
    real secondpart = sqr(y) + sqr(bzc);
    real Tp = mw_sqrt(sqr(a + x) + secondpart);
    real Tm = mw_sqrt(sqr(a - x) + secondpart);

    mwvector force = ZERO_VECTOR;
    force.x = -2.*x/Tp/Tm/(Tp+Tm);
    force.y = -y/2./Tp/Tm*(Tp+Tm-4.*sqr(x)/(Tp+Tm))/secondpart;
    force.z = force.y*z/y*bzc/zc;
    
    //undo the pos rotation and calculate acceleration from the force vector we got
    mwvector acc = ZERO_VECTOR;
    real cp = cos (curAngle);
    real sp = sin (curAngle);
    acc.x=cp*force.x-sp*force.y;
    acc.y=sp*force.x+cp*force.y;
    acc.z=force.z;
    
    acc.x = acc.x*amp;
    acc.y = acc.y*amp;
    acc.z = acc.z*amp;

    return acc;
}


/*If you want to test the time dependency of the bar with the bar as a point mass, comment out 
the above function and uncomment the one below*/

/*
static inline mwvector orbitingBarAccel(const Disk* disk, mwvector pos, real r, real time)
{
    //mw_printf("Calculating Acceleration\n");
    //mw_printf("[X,Y,Z] = [%.15f,%.15f,%.15f]\n",X(pos),Y(pos),Z(pos));
    //mw_printf("r = %.15f\n", r);

    mwvector pointPos = ZERO_VECTOR;
    pointPos.z = 0;
    real curAngle = (disk->patternSpeed * time * -1)+disk->startAngle;
    curAngle = curAngle - M_PI;//this is because the sun is negative in our coordinate system
    pointPos.x = cos (curAngle) * disk->scaleLength; //this is assuming top-down
    pointPos.y = sin (curAngle) * disk->scaleLength;

    real dist = mw_distv(pos, pointPos);

    mwvector acc = mw_divvs(mw_subv(pos, pointPos), dist);//get direction from pos to pointPos
    real totalAcc = disk->mass/(dist*dist);//a = Gm/r^2
    acc = mw_mulvs(acc, totalAcc);

    //mw_printf("curAngle: %.15f\n", curAngle);
    //mw_printf("pointPos: [%.15f,%.15f,%.15f]\n", X(pointPos), Y(pointPos), Z(pointPos));
    //mw_printf("Accel: [%.15f,%.15f,%.15f]\n", X(acc), Y(acc), Z(acc));
    //mw_printf("point x acc: %.15f\n", X(acc));
    //mw_printf("point y acc: %.15f\n", Y(acc));
    //mw_printf("point z acc: %.15f\n", Z(acc));
    return acc;
}
*/

static inline mwvector logHaloAccel(const Halo* halo, mwvector pos)
{
    mwvector acc = ZERO_VECTOR;

    const real v0 = halo->vhalo;
    const real q  = halo->flattenZ;
    const real d  = halo->scaleLength;

    const real denom = sqr(d) + sqr(X(pos)) + sqr(Y(pos)) + sqr(Z(pos)/q);
    const real k = -2.0*v0*v0/denom;

    X(acc) = k * X(pos);
    Y(acc) = k * Y(pos);
    Z(acc) = k * Z(pos)/(q*q);

    return acc;
}

static inline mwvector SphericalNFWerkalHaloAccel(const Halo* halo, mwvector pos, real r)
{
    const real a = halo->scaleLength;
    const real M  = halo->mass;

    const real ar = a + r;
    static real s_nfw_erkal_c = 0.0;
    static int s_nfw_erkal_init = 0;
    if (mw_unlikely(!s_nfw_erkal_init))
    {
        s_nfw_erkal_c = mw_log(1.0 + 15.3) - (15.3 / (1.0 + 15.3));  //c = 15.3
        s_nfw_erkal_init = 1;
    }
    const real tmp = M / s_nfw_erkal_c;
    const real c = tmp*(r - (ar*mw_log(1 + (r/a))))/(r*r*r*ar);							

    return mw_mulvs(pos, c);
}

static inline mwvector nfwHaloAccel(const Halo* h, mwvector pos, real r)
{
    const real a = h->scaleLength;
    const real M = sqr(h->vhalo)*a/0.2162165954; /*Maximum of [ln(1+x)/x - 1/(1+x)]*/
    const real ar = a + r;

    const real c = (-M/sqr(r))*(mw_log(ar/a)/r - 1/ar);

    return mw_mulvs(pos, c);
}

/* CHECKME: Seems to have precision related issues for a small number of cases for very small qy */
static inline mwvector triaxialHaloAccel(const Halo* h, mwvector pos, real r)  /** Triaxial Logarithmic **/
{
    mwvector acc = ZERO_VECTOR;

    /* TODO: More things here can be cached */
    const real qzs      = sqr(h->flattenZ);
    const real rhalosqr = sqr(h->scaleLength);
    const real mvsqr    = -sqr(h->vhalo);

    const real xsqr = sqr(X(pos));
    const real ysqr = sqr(Y(pos));
    const real zsqr = sqr(Z(pos));

    const real arst  = rhalosqr + (h->c1 * xsqr) + (h->c3 * X(pos) * Y(pos)) + (h->c2 * ysqr);
    const real arst2 = (zsqr / qzs) + arst;

    X(acc) = mvsqr * (((2.0 * h->c1) * X(pos)) + (h->c3 * Y(pos)) ) / arst2;

    Y(acc) = mvsqr * (((2.0 * h->c2) * Y(pos)) + (h->c3 * X(pos)) ) / arst2;

    Z(acc) = (2.0 * mvsqr * Z(pos)) / ((qzs * arst) + zsqr);

    return acc;
}

static inline mwvector ASHaloAccel(const Halo* h, mwvector pos, real r)
{
    const real gam = h->gamma;
    const real lam = h->lambda;
    const real M = h->mass;
    const real a = h->scaleLength;
    const real scaleR = r/a;
    const real scaleL = lam/a;
    real c;

    if (r<lam)
    {    const real sr_g = mw_pow(scaleR, gam - 1.0);
         c = -(M/(a*r))*sr_g/(1.0+sr_g);
    }
    else
    {    c = -(M/sqr(r))*mw_pow(scaleL,gam)/(1.0+mw_pow(scaleL,gam-1.0));
    }

    return mw_mulvs(pos, c/r);
}

static inline mwvector WEHaloAccel(const Halo* h, mwvector pos, real r)
{
    const real a = h->scaleLength;
    const real M = h->mass;
    const real sum2 = sqr(a) + sqr(r);

    const real c = (-M/r)*(a + mw_sqrt(sum2))/(sum2 + a*mw_sqrt(sum2));

    return mw_mulvs(pos, c/r);

}

static inline mwvector NFWMHaloAccel(const Halo* h, mwvector pos, real r)
{
    const real a = h->scaleLength;
    const real M = h->mass;
    const real ar = a + r;

    const real c = (-M/sqr(r))*(mw_log(ar/a)/r - 1/ar);

    return mw_mulvs(pos, c);

}

static inline mwvector plummerHaloAccel(const Halo* h, mwvector pos, real r)
{
    const real tmp = mw_sqrt(sqr(h->scaleLength) + sqr(r));

    return mw_mulvs(pos, -h->mass / cube(tmp));
}

static inline mwvector hernquistHaloAccel(const Halo* h, mwvector pos, real r)
{
    const real tmp = h->scaleLength + r;

    return mw_mulvs(pos, -h->mass / (r * sqr(tmp)));
}

static inline mwvector ninkovicHaloAccel(const Halo* h, mwvector pos, real r)      /*Special case of Ninkovic Halo (l1=0,l2=3,l3=2) (Ninkovic 2017)*/
{
    const real rho0 = h->rho0;
    const real a = h->scaleLength;
    const real lambda = h->lambda;

    const real z = r/a;
    const real zl = lambda/a;
    const real f = 4.0*pi/3.0*rho0*cube(a);

    real mass_enc;

    if (r > lambda)
    {
        mass_enc = f*(mw_log(1.0+cube(zl)) - cube(zl)/(1+cube(zl)));
    }
    else
    {
        mass_enc = f*(mw_log(1.0+cube(z)) - cube(z)/(1+cube(zl)));
    }

    mwvector acc = mw_mulvs(pos, -mass_enc/cube(r));

    return acc;
}

mwvector nbExtAcceleration(const Potential* pot, mwvector pos, real time)
{
    mwvector acc = ZERO_VECTOR, acctmp = ZERO_VECTOR;
    const real limit = 0.00390625; /* exact 2.0^-8 */

    /* Change r if less than limit. */
    const real posAbs = mw_absv(pos);
    const real r = (posAbs <= limit) ? limit : posAbs;

    /*Calculate the Disk Accelerations*/
    switch (pot->disk.type)
    {
        case FreemanDisk:
            acc = freemanDiskAccel(&pot->disk, pos, r);
            break;
        case MiyamotoNagaiDisk:
            acc = miyamotoNagaiDiskAccel(&pot->disk, pos, r);
            break;
        case DoubleExponentialDisk:
            acc = doubleExponentialDiskAccel(&pot->disk, pos, r);
            break;
        case Sech2ExponentialDisk:
            acc = sech2ExponentialDiskAccel(&pot->disk, pos, r);
            break;
        case OrbitingBar:
            acc = orbitingBarAccel(&pot->disk, pos, r, time);
            break;
        case NoDisk:
            X(acc) = 0.0;
            Y(acc) = 0.0;
            Z(acc) = 0.0;
            break;
        case InvalidDisk:
        default:
            mw_fail("Invalid primary disk type in external acceleration\n");
    }

    /*Calculate Second Disk Accelerations*/
    switch (pot->disk2.type)
    {
        case FreemanDisk:
            acctmp = freemanDiskAccel(&pot->disk2, pos, r);
            break;
        case MiyamotoNagaiDisk:
            acctmp = miyamotoNagaiDiskAccel(&pot->disk2, pos, r);
            break;
        case DoubleExponentialDisk:
            acctmp = doubleExponentialDiskAccel(&pot->disk2, pos, r);
            break;
        case Sech2ExponentialDisk:
            acctmp = sech2ExponentialDiskAccel(&pot->disk2, pos, r);
            break;
        case OrbitingBar:
            acctmp = orbitingBarAccel(&pot->disk2, pos, r, time);
            break;
        case NoDisk:
            X(acctmp) = 0.0;
            Y(acctmp) = 0.0;
            Z(acctmp) = 0.0;
            break;
        case InvalidDisk:
        default:
            mw_fail("Invalid secondary disk type in external acceleration\n");
    }
    mw_incaddv(acc, acctmp);

    /*Calculate the Halo Accelerations*/
    switch (pot->halo.type)
    {
        case LogarithmicHalo:
            acctmp = logHaloAccel(&pot->halo, pos);
            break;
        case NFWHalo:
            acctmp = nfwHaloAccel(&pot->halo, pos, r);
            break;
        case TriaxialHalo:
            acctmp = triaxialHaloAccel(&pot->halo, pos, r);
            break;
        case CausticHalo:
            acctmp = causticHaloAccel(&pot->halo, pos, r);
            break;
        case AllenSantillanHalo:
            acctmp = ASHaloAccel(&pot->halo, pos, r);
            break;
        case WilkinsonEvansHalo:
            acctmp = WEHaloAccel(&pot->halo, pos, r);
            break;
        case NFWMassHalo:
            acctmp = NFWMHaloAccel(&pot->halo, pos, r);
            break;
        case PlummerHalo:
            acctmp = plummerHaloAccel(&pot->halo, pos, r);
            break;
        case HernquistHalo:
            acctmp = hernquistHaloAccel(&pot->halo, pos, r);
            break;
        case NinkovicHalo:
            acctmp = ninkovicHaloAccel(&pot->halo, pos, r);
            break;
        case SphericalNFWerkalHalo:
	        acctmp = SphericalNFWerkalHaloAccel(&pot->halo, pos, r);
            break;
        case NoHalo:
            X(acctmp) = 0.0;
            Y(acctmp) = 0.0;
            Z(acctmp) = 0.0;
            break;
        case InvalidHalo:
        default:
            mw_fail("Invalid halo type in external acceleration\n");
    }
    mw_incaddv(acc, acctmp);

    /*Calculate the Bulge Accelerations*/
    switch (pot->sphere[0].type)
    {
        case HernquistSpherical:
            acctmp = hernquistSphericalAccel(&pot->sphere[0], pos, r);
            break;
        case PlummerSpherical:
            acctmp = plummerSphericalAccel(&pot->sphere[0], pos, r);
            break;
        case NoSpherical:
            X(acctmp) = 0.0;
            Y(acctmp) = 0.0;
            Z(acctmp) = 0.0;
            break;
        case InvalidSpherical:
        default:
            mw_fail("Invalid bulge type in external acceleration\n");
    }
    mw_incaddv(acc, acctmp);

    /*For debugging acceleration values*/
//    if (!isfinite(mw_absv(acc)))
//    {
//        mw_printf("ERROR: UNNATURAL ACCELERATION CALCULATED!\n");
//        mw_printf("[X,Y,Z] = [%.15f,%.15f,%.15f]\n",X(pos),Y(pos),Z(pos));
//        mw_printf("Acceleration = %.15f \n",mw_absv(acc));
//    }

    return acc;
}


mwvector LMCAcceleration(const int LMCfunction, const mwvector pos, const mwvector pos1, const real mass, const real scale, const real scale2)
{
    mwvector lmcAcc;
    
    switch (LMCfunction) 
    {
        case 1:
            lmcAcc = plummerLmcAccel(pos, pos1, mass, scale);
            break;
        case 2:
            lmcAcc = hernquistLmcAccel(pos, pos1, mass, scale);
            break;
	    case 3:
	        lmcAcc = cutoffhernquistLmcAccel(pos, pos1, mass, scale, scale2);
	        break;
        default:
            mw_fail("Invalid LMC type in external acceleration\n");
            break;
    }
    return lmcAcc;
}

#ifdef NB_HAVE_EXT_AVX2

static const double kCrLn2Hi = 0x1.62e42fefa3800p-1;
static const double kCrLn2Lo = 0x1.ef35793c76730p-45;

static const double kCrLogR[129] = {
    0x1.0000000000000p+0, 0x1.fc00000000000p-1, 0x1.f800000000000p-1, 0x1.f400000000000p-1,
    0x1.f000000000000p-1, 0x1.ed00000000000p-1, 0x1.e900000000000p-1, 0x1.e500000000000p-1,
    0x1.e200000000000p-1, 0x1.de00000000000p-1, 0x1.db00000000000p-1, 0x1.d700000000000p-1,
    0x1.d400000000000p-1, 0x1.d100000000000p-1, 0x1.ce00000000000p-1, 0x1.ca00000000000p-1,
    0x1.c700000000000p-1, 0x1.c400000000000p-1, 0x1.c100000000000p-1, 0x1.be00000000000p-1,
    0x1.bb00000000000p-1, 0x1.b800000000000p-1, 0x1.b500000000000p-1, 0x1.b200000000000p-1,
    0x1.af00000000000p-1, 0x1.ac00000000000p-1, 0x1.aa00000000000p-1, 0x1.a700000000000p-1,
    0x1.a400000000000p-1, 0x1.a100000000000p-1, 0x1.9f00000000000p-1, 0x1.9c00000000000p-1,
    0x1.9a00000000000p-1, 0x1.9700000000000p-1, 0x1.9500000000000p-1, 0x1.9200000000000p-1,
    0x1.9000000000000p-1, 0x1.8d00000000000p-1, 0x1.8b00000000000p-1, 0x1.8800000000000p-1,
    0x1.8600000000000p-1, 0x1.8400000000000p-1, 0x1.8200000000000p-1, 0x1.7f00000000000p-1,
    0x1.7d00000000000p-1, 0x1.7b00000000000p-1, 0x1.7900000000000p-1, 0x1.7600000000000p-1,
    0x1.7400000000000p-1, 0x1.7200000000000p-1, 0x1.7000000000000p-1, 0x1.6e00000000000p-1,
    0x1.6c00000000000p-1, 0x1.6a00000000000p-1, 0x1.6800000000000p-1, 0x1.6600000000000p-1,
    0x1.6400000000000p-1, 0x1.6200000000000p-1, 0x1.6000000000000p-1, 0x1.5e00000000000p-1,
    0x1.5d00000000000p-1, 0x1.5b00000000000p-1, 0x1.5900000000000p-1, 0x1.5700000000000p-1,
    0x1.5500000000000p-1, 0x1.5400000000000p-1, 0x1.5200000000000p-1, 0x1.5000000000000p-1,
    0x1.4e00000000000p-1, 0x1.4d00000000000p-1, 0x1.4b00000000000p-1, 0x1.4900000000000p-1,
    0x1.4800000000000p-1, 0x1.4600000000000p-1, 0x1.4400000000000p-1, 0x1.4300000000000p-1,
    0x1.4100000000000p-1, 0x1.4000000000000p-1, 0x1.3e00000000000p-1, 0x1.3d00000000000p-1,
    0x1.3b00000000000p-1, 0x1.3a00000000000p-1, 0x1.3800000000000p-1, 0x1.3700000000000p-1,
    0x1.3500000000000p-1, 0x1.3400000000000p-1, 0x1.3200000000000p-1, 0x1.3100000000000p-1,
    0x1.2f00000000000p-1, 0x1.2e00000000000p-1, 0x1.2d00000000000p-1, 0x1.2b00000000000p-1,
    0x1.2a00000000000p-1, 0x1.2900000000000p-1, 0x1.2700000000000p-1, 0x1.2600000000000p-1,
    0x1.2500000000000p-1, 0x1.2300000000000p-1, 0x1.2200000000000p-1, 0x1.2100000000000p-1,
    0x1.1f00000000000p-1, 0x1.1e00000000000p-1, 0x1.1d00000000000p-1, 0x1.1c00000000000p-1,
    0x1.1a00000000000p-1, 0x1.1900000000000p-1, 0x1.1800000000000p-1, 0x1.1700000000000p-1,
    0x1.1600000000000p-1, 0x1.1500000000000p-1, 0x1.1300000000000p-1, 0x1.1200000000000p-1,
    0x1.1100000000000p-1, 0x1.1000000000000p-1, 0x1.0f00000000000p-1, 0x1.0e00000000000p-1,
    0x1.0d00000000000p-1, 0x1.0b00000000000p-1, 0x1.0a00000000000p-1, 0x1.0900000000000p-1,
    0x1.0800000000000p-1, 0x1.0700000000000p-1, 0x1.0600000000000p-1, 0x1.0500000000000p-1,
    0x1.0400000000000p-1, 0x1.0300000000000p-1, 0x1.0200000000000p-1, 0x1.0100000000000p-1,
    0x1.0000000000000p-1
};

static const double kCrLogHi[129] = {
    0x0.0p+0, 0x1.010157588de71p-7, 0x1.0205658935847p-6, 0x1.8492528c8cabfp-6,
    0x1.0415d89e74444p-5, 0x1.35c8bfaa1306bp-5, 0x1.788595a3577bap-5, 0x1.bbcebfc68f420p-5,
    0x1.eea31c006b87cp-5, 0x1.1973bd1465567p-4, 0x1.333d7f8183f4bp-4, 0x1.55e10050e0384p-4,
    0x1.700d30aeac0e1p-4, 0x1.8a6477a91dc29p-4, 0x1.a4e7640b1bc38p-4, 0x1.c885801bc4b23p-4,
    0x1.e3707ee30487bp-4, 0x1.fe89139dbd566p-4, 0x1.0ce7ecdccc28dp-3, 0x1.1aa2b7e23f72ap-3,
    0x1.28753bc11aba5p-3, 0x1.365fcb0159016p-3, 0x1.4462b9dc9b3dcp-3, 0x1.527e5e4a1b58dp-3,
    0x1.60b3100b09476p-3, 0x1.6f0128b756abcp-3, 0x1.7898d85444c73p-3, 0x1.871213750e994p-3,
    0x1.95a5adcf7017fp-3, 0x1.a454082e6ab05p-3, 0x1.ae2ca6f672bd4p-3, 0x1.bd087383bd8adp-3,
    0x1.c6ffbc6f00f71p-3, 0x1.d60a17f903515p-3, 0x1.e020cc6235ab5p-3, 0x1.ef5ade4dcffe6p-3,
    0x1.f991c6cb3b379p-3, 0x1.047e60cde83b8p-2, 0x1.09aa572e6c6d4p-2, 0x1.1178e8227e47cp-2,
    0x1.16b5ccbacfb73p-2, 0x1.1bf99635a6b95p-2, 0x1.214456d0eb8d4p-2, 0x1.2941afb186b7cp-2,
    0x1.2e9e2bce12286p-2, 0x1.3401e12aecba1p-2, 0x1.396ce359bbf54p-2, 0x1.419b423d5e8c7p-2,
    0x1.4718dc271c41bp-2, 0x1.4c9e09e172c3cp-2, 0x1.522ae0738a3d8p-2, 0x1.57bf753c8d1fbp-2,
    0x1.5d5bddf595f30p-2, 0x1.630030b3aac49p-2, 0x1.68ac83e9c6a14p-2, 0x1.6e60ee6af1972p-2,
    0x1.741d876c67bb1p-2, 0x1.79e26687cfb3ep-2, 0x1.7fafa3bd8151cp-2, 0x1.85855776dcbfbp-2,
    0x1.8873658327ccfp-2, 0x1.8e55f9b349b83p-2, 0x1.9441434a03259p-2, 0x1.9a355c33bd6bap-2,
    0x1.a0325ed14fda4p-2, 0x1.a33440224fa79p-2, 0x1.a93ed3c8ad9e3p-2, 0x1.af5295248cdd0p-2,
    0x1.b56fa04462909p-2, 0x1.b881aa659bc93p-2, 0x1.beacd9e271ad1p-2, 0x1.c4e19b84723c2p-2,
    0x1.c7ff9c74554c9p-2, 0x1.ce42f18064743p-2, 0x1.d490246defa6bp-2, 0x1.d7ba7ad9e7da0p-2,
    0x1.de16b56ef90f0p-2, 0x1.e148a1a2726cep-2, 0x1.e7b42c3ddad73p-2, 0x1.eaedd2eac990cp-2,
    0x1.f168f7fb05c52p-2, 0x1.f4aa7ee03192dp-2, 0x1.fb358af7a4884p-2, 0x1.fe7f18eb03d3ep-2,
    0x1.028d2d6a963f4p-1, 0x1.04360be7603adp-1, 0x1.078bf0533c568p-1, 0x1.0938fae5d8e9bp-1,
    0x1.0c974c89431cep-1, 0x1.0e4898611cce1p-1, 0x1.0ffb54213a476p-1, 0x1.1365252bf0865p-1,
    0x1.151c3f6f29612p-1, 0x1.16d4d38c119fap-1, 0x1.1a4a738b7a33cp-1, 0x1.1c07849ae6007p-1,
    0x1.1dc619de06944p-1, 0x1.2147dba47a394p-1, 0x1.230b0d8bebc98p-1, 0x1.24cfce6f80d9ap-1,
    0x1.285e0842ca384p-1, 0x1.2a2786d0ec107p-1, 0x1.2bf29f9841c3bp-1, 0x1.2dbf557b0df43p-1,
    0x1.315da4434068bp-1, 0x1.332f4314ad796p-1, 0x1.35028ad9d8c86p-1, 0x1.36d77e9d34fd7p-1,
    0x1.38ae2171976e7p-1, 0x1.3a86767257111p-1, 0x1.3e3c43918f76cp-1, 0x1.4019c2125ca93p-1,
    0x1.41f8ff8471d61p-1, 0x1.43d9ff2f923c5p-1, 0x1.45bcc464c893ap-1, 0x1.47a1527e8a2d3p-1,
    0x1.4987ace0dabb0p-1, 0x1.4d59d43fdaba2p-1, 0x1.4f45a835a4e19p-1, 0x1.513356667fc57p-1,
    0x1.5322e26867857p-1, 0x1.55144fdbcbd62p-1, 0x1.5707a26bb8c66p-1, 0x1.58fcddce004c4p-1,
    0x1.5af405c3649e0p-1, 0x1.5ced1e17c35c5p-1, 0x1.5ee82aa241920p-1, 0x1.60e52f45788e3p-1,
    0x1.62e42fefa39efp-1
};

static const double kCrLogLo[129] = {
    0x0.0p+0, 0x1.46662d417ced0p-62, 0x1.27c8e8416e71fp-60, -0x1.d192d0619fa67p-60,
    0x1.c05cf1d753622p-59, -0x1.50830a65543a4p-63, 0x1.e5ef898b67923p-59, 0x1.e5cf3a0f56f72p-60,
    -0x1.3e4fc93b7b66cp-59, -0x1.7558367a6acf6p-59, 0x1.a92afc8ef70b1p-58, -0x1.45f9d61c68c1bp-58,
    -0x1.72566212cdd05p-61, -0x1.fa83214904842p-59, -0x1.5b5ca203e4259p-58, 0x1.a38cb559a6706p-58,
    0x1.09ccecd579d99p-58, -0x1.ac9f4215f9393p-58, -0x1.692a0055dc959p-57, -0x1.c6ef1d9b2ef7ep-59,
    -0x1.6394d9fa33311p-57, 0x1.7d411a5b944adp-58, -0x1.629c46c186385p-58, -0x1.71a9682395bfdp-61,
    -0x1.5b2623e05016bp-58, -0x1.8de59c21e166cp-57, 0x1.ef8f6ebcfb201p-58, 0x1.d685f35eea2a0p-57,
    0x1.142c507fb7a3dp-58, 0x1.df207dc5c34c6p-58, 0x1.ab5ca9eaa088ap-57, 0x1.dd355f6a516d7p-60,
    -0x1.8e58b2c57a4a5p-57, -0x1.c0df841a71b7ap-57, 0x1.fea48dd7b81d1p-58, -0x1.08ab2ddc708a0p-58,
    0x1.f665066f980a2p-57, -0x1.0779634061cbcp-56, 0x1.43c2e68684d53p-57, -0x1.0e63a5f01c691p-57,
    0x1.66fbd28b40935p-56, -0x1.12aeb84249223p-57, 0x1.f7ae91aeba60ap-57, -0x1.856e61c515740p-57,
    0x1.8251a3b83d97ap-62, -0x1.cd55b8a4746c0p-58, -0x1.ce2b31b31e8b0p-58, 0x1.0dbb243827392p-57,
    0x1.8fb4c14c56eefp-60, -0x1.123615b147a5dp-58, -0x1.8f7e9b38a6979p-57, -0x1.0908d15f88b63p-57,
    -0x1.6541148cbb8a2p-56, 0x1.dc18ce51fff99p-57, 0x1.a64eadd740178p-58, 0x1.657c222d868cdp-58,
    0x1.84a4ee3059583p-56, -0x1.c168817443f22p-56, -0x1.219024acd3b77p-58, -0x1.486666443b153p-56,
    -0x1.c43eff892d8d0p-58, 0x1.e2763763baffcp-56, 0x1.c0e4afffa1b77p-56, -0x1.959578e82a9d9p-57,
    0x1.efa7950fb57e7p-56, -0x1.ba8062860ae23p-57, 0x1.bcafa9de97203p-56, 0x1.9d56c45dd3e86p-56,
    0x1.494b610665378p-56, 0x1.29d3a2d1b2176p-56, 0x1.376dc3cda889fp-56, -0x1.6e6b67ccb006ap-56,
    0x1.223eadb651b4ap-57, 0x1.0798270b29f39p-56, 0x1.d7f4d3b3d406bp-56, -0x1.15dc45192db3fp-56,
    0x1.19fcdfc8ea4f4p-56, -0x1.ac81cc8a4dfb8p-56, 0x1.57d646a17bc6ap-56, 0x1.9d6bc9a591edep-57,
    0x1.2fd60fce475cfp-59, -0x1.0d487f5aba5e5p-57, 0x1.7e8f05924d259p-57, 0x1.5c6299030cfddp-58,
    0x1.ff6181e8400ccp-55, -0x1.17f9e54e78104p-57, 0x1.2241edf5fd1f7p-57, -0x1.1f5e313ed5944p-60,
    -0x1.fac191a23c9cdp-56, 0x1.3300f002e836ep-55, -0x1.08822a328336cp-56, -0x1.e96778ad07bbbp-56,
    0x1.342eb628dba17p-56, 0x1.d7508e57620b2p-55, 0x1.58930213c987dp-55, 0x1.59bddae1ccce2p-56,
    0x1.b50bb38388177p-57, -0x1.5433d723a4c74p-55, -0x1.fcc8dbccc25cbp-57, 0x1.a5268d21148c6p-55,
    -0x1.d93cc9506f200p-55, -0x1.6a0c343be95dcp-56, 0x1.470c3a76fd89cp-57, -0x1.b941ee770436bp-56,
    0x1.6c3a5f12642c9p-57, -0x1.6c3d4e8a817bap-55, -0x1.f01ab6065515cp-56, -0x1.030a8308afc73p-55,
    0x1.21512aa596ea3p-55, 0x1.700f448ce4d66p-56, 0x1.59673d064b8bap-55, 0x1.86cf0f38b461ap-57,
    0x1.eeba65347de21p-58, -0x1.84f481051f71ap-56, 0x1.45b00234d80aap-57, 0x1.2541aca7d5844p-55,
    0x1.f68ae35979f60p-55, -0x1.34d6c7eb974a5p-57, 0x1.d749362382a77p-56, 0x1.ca64cc3d52c87p-56,
    0x1.988ba4aea614dp-56, 0x1.d66a6522e0f04p-55, 0x1.80bff3303dd48p-55, -0x1.c801a2d42e96cp-55,
    -0x1.6714fbcd8135bp-55, 0x1.6812a0aac67dep-55, 0x1.1c066d235ee63p-56, 0x1.d4bcd02c7194cp-55,
    0x1.abc9e3b39803fp-56
};

NB_EXT_AVX2_INLINE void nb_two_sqr_avx2(__m256d x, __m256d splitMask, __m256d* p_out, __m256d* e_out)
{
    __m256d p  = _mm256_mul_pd(x, x);
    __m256d xh = _mm256_and_pd(x, splitMask);
    __m256d xl = _mm256_sub_pd(x, xh);
    __m256d e  = _mm256_add_pd(
        _mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(xh, xh), p),
                      _mm256_mul_pd(_mm256_add_pd(xh, xh), xl)),
        _mm256_mul_pd(xl, xl));
    *p_out = p;
    *e_out = e;
}

NB_EXT_AVX2_INLINE void nb_two_prod_avx2(__m256d x, __m256d y, __m256d splitMask, __m256d* p_out, __m256d* e_out)
{
    __m256d p  = _mm256_mul_pd(x, y);
    __m256d xh = _mm256_and_pd(x, splitMask);
    __m256d xl = _mm256_sub_pd(x, xh);
    __m256d yh = _mm256_and_pd(y, splitMask);
    __m256d yl = _mm256_sub_pd(y, yh);
    __m256d e  = _mm256_add_pd(
        _mm256_add_pd(
            _mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(xh, yh), p),
                          _mm256_mul_pd(xh, yl)),
            _mm256_mul_pd(xl, yh)),
        _mm256_mul_pd(xl, yl));
    *p_out = p;
    *e_out = e;
}

NB_EXT_AVX2_INLINE void nb_two_sum_avx2(__m256d a, __m256d b, __m256d* s_out, __m256d* e_out)
{
    __m256d s = _mm256_add_pd(a, b);
    __m256d v = _mm256_sub_pd(s, a);
    __m256d e = _mm256_add_pd(_mm256_sub_pd(a, _mm256_sub_pd(s, v)), _mm256_sub_pd(b, v));
    *s_out = s;
    *e_out = e;
}

NB_EXT_AVX2_INLINE void nb_fast_two_sum_avx2(__m256d a, __m256d b, __m256d* s_out, __m256d* e_out)
{
    __m256d s = _mm256_add_pd(a, b);
    __m256d e = _mm256_sub_pd(b, _mm256_sub_pd(s, a));
    *s_out = s;
    *e_out = e;
}

/* Correctly rounded (bit-identical to crlibm pow_rn(x, 3.0)) zero-FMA AVX2 x^3 */
NB_EXT_AVX2_INLINE __m256d nb_cr_pow3_avx2(__m256d x)
{
    const __m256d splitMask = _mm256_castsi256_pd(_mm256_set1_epi64x((long long) 0xFFFFFFFFF8000000ULL));
    const __m256d absMask   = _mm256_castsi256_pd(_mm256_set1_epi64x((long long) 0x7FFFFFFFFFFFFFFFULL));
    const __m256d vMin      = _mm256_set1_pd(1.0e-90);
    const __m256d vMax      = _mm256_set1_pd(1.0e+90);
    const __m256d epsScale  = _mm256_set1_pd(0x1.0p-90);

    __m256d p2h, p2l, p3h, e, hi, r;
    nb_two_sqr_avx2(x, splitMask, &p2h, &p2l);
    nb_two_prod_avx2(p2h, x, splitMask, &p3h, &e);
    __m256d lo = _mm256_add_pd(e, _mm256_mul_pd(p2l, x));
    nb_fast_two_sum_avx2(p3h, lo, &hi, &r);

    __m256d eps  = _mm256_mul_pd(_mm256_and_pd(hi, absMask), epsScale);
    __m256d up   = _mm256_add_pd(hi, _mm256_add_pd(r, eps));
    __m256d dn   = _mm256_add_pd(hi, _mm256_sub_pd(r, eps));
    __m256d ax   = _mm256_and_pd(x, absMask);
    __m256d ok   = _mm256_and_pd(
        _mm256_and_pd(_mm256_cmp_pd(ax, vMin, _CMP_GE_OQ), _mm256_cmp_pd(ax, vMax, _CMP_LE_OQ)),
        _mm256_cmp_pd(up, dn, _CMP_EQ_OQ));
    int okMask = _mm256_movemask_pd(ok);
    if (mw_unlikely(okMask != 0xF))
    {
        double xs[4], hs[4];
        _mm256_storeu_pd(xs, x);
        _mm256_storeu_pd(hs, hi);
        for (int j = 0; j < 4; ++j)
        {
            if (!(okMask & (1 << j)))
                hs[j] = mw_pow(xs[j], 3.0);
        }
        hi = _mm256_loadu_pd(hs);
    }
    return hi;
}

/* Correctly rounded (bit-identical to crlibm pow_rn(x, 1.5)) zero-FMA AVX2 x^1.5 */
NB_EXT_AVX2_INLINE __m256d nb_cr_pow1p5_avx2(__m256d x)
{
    const __m256d splitMask = _mm256_castsi256_pd(_mm256_set1_epi64x((long long) 0xFFFFFFFFF8000000ULL));
    const __m256d absMask   = _mm256_castsi256_pd(_mm256_set1_epi64x((long long) 0x7FFFFFFFFFFFFFFFULL));
    const __m256d vMin      = _mm256_set1_pd(1.0e-180);
    const __m256d vMax      = _mm256_set1_pd(1.0e+180);
    const __m256d epsScale  = _mm256_set1_pd(0x1.0p-90);

    __m256d s = _mm256_sqrt_pd(x);
    __m256d s2h, s2l, ph, e, hi, r;
    nb_two_sqr_avx2(s, splitMask, &s2h, &s2l);
    __m256d rem = _mm256_sub_pd(_mm256_sub_pd(x, s2h), s2l);
    __m256d sl  = _mm256_div_pd(rem, _mm256_add_pd(s, s));
    nb_two_prod_avx2(x, s, splitMask, &ph, &e);
    __m256d lo = _mm256_add_pd(e, _mm256_mul_pd(x, sl));
    nb_fast_two_sum_avx2(ph, lo, &hi, &r);

    __m256d eps  = _mm256_mul_pd(_mm256_and_pd(hi, absMask), epsScale);
    __m256d up   = _mm256_add_pd(hi, _mm256_add_pd(r, eps));
    __m256d dn   = _mm256_add_pd(hi, _mm256_sub_pd(r, eps));
    __m256d ok   = _mm256_and_pd(
        _mm256_and_pd(_mm256_cmp_pd(x, vMin, _CMP_GE_OQ), _mm256_cmp_pd(x, vMax, _CMP_LE_OQ)),
        _mm256_cmp_pd(up, dn, _CMP_EQ_OQ));
    int okMask = _mm256_movemask_pd(ok);
    if (mw_unlikely(okMask != 0xF))
    {
        double xs[4], hs[4];
        _mm256_storeu_pd(xs, x);
        _mm256_storeu_pd(hs, hi);
        for (int j = 0; j < 4; ++j)
        {
            if (!(okMask & (1 << j)))
                hs[j] = mw_pow(xs[j], 1.5);
        }
        hi = _mm256_loadu_pd(hs);
    }
    return hi;
}

/* Correctly rounded (bit-identical to crlibm log_rn(x)) zero-FMA AVX2 ln(x) */
NB_EXT_AVX2_INLINE __m256d nb_cr_log_avx2(__m256d x)
{
    const __m256d splitMask = _mm256_castsi256_pd(_mm256_set1_epi64x((long long) 0xFFFFFFFFF8000000ULL));
    const __m256d absMask   = _mm256_castsi256_pd(_mm256_set1_epi64x((long long) 0x7FFFFFFFFFFFFFFFULL));
    const __m256d vMin      = _mm256_set1_pd(0x1.0p-900);
    const __m256d vMax      = _mm256_set1_pd(0x1.0p+900);

    uint64_t bits[4];
    _mm256_storeu_si256((__m256i*) bits, _mm256_castpd_si256(x));

    double ev[4], mv[4], rkv[4];
    int kv[4];
    for (int j = 0; j < 4; ++j)
    {
        uint64_t b = bits[j];
        int e = (int) ((b >> 52) & 0x7FFu) - 1023;
        uint64_t mb = b & 0x000FFFFFFFFFFFFFULL;
        uint64_t m_bits = mb | 0x3FF0000000000000ULL;
        union { uint64_t u; double d; } conv;
        conv.u = m_bits;
        int k = (int) ((mb + (1ULL << 44)) >> 45);
        rkv[j] = kCrLogR[k];
        /* Fold k == 128 (rk = 0.5) into e + 1, k = 0 so x near 1-eps avoids ln(2) hi/lo cancellation. */
        if (k == 128)
        {
            e += 1;
            k = 0;
        }
        ev[j] = (double) e;
        mv[j] = conv.d;
        kv[j] = k;
    }

    __m256d ve  = _mm256_loadu_pd(ev);
    __m256d vm  = _mm256_loadu_pd(mv);
    __m256d vrk = _mm256_loadu_pd(rkv);
    __m256d vlh = _mm256_set_pd(kCrLogHi[kv[3]], kCrLogHi[kv[2]], kCrLogHi[kv[1]], kCrLogHi[kv[0]]);
    __m256d vll = _mm256_set_pd(kCrLogLo[kv[3]], kCrLogLo[kv[2]], kCrLogLo[kv[1]], kCrLogLo[kv[0]]);

    /* Exact range reduction: uh + ul = rk * m - 1.0 */
    __m256d mh = _mm256_and_pd(vm, splitMask);
    __m256d ml = _mm256_sub_pd(vm, mh);
    __m256d t1 = _mm256_sub_pd(_mm256_mul_pd(vrk, mh), _mm256_set1_pd(1.0));
    __m256d t2 = _mm256_mul_pd(vrk, ml);
    __m256d uh, ul;
    nb_two_sum_avx2(t1, t2, &uh, &ul);

    /* -0.5 * u^2 */
    __m256d u2h, u2l;
    nb_two_sqr_avx2(uh, splitMask, &u2h, &u2l);
    __m256d mhalf = _mm256_set1_pd(-0.5);
    __m256d q2h = _mm256_mul_pd(mhalf, u2h);
    __m256d q2l = _mm256_sub_pd(_mm256_mul_pd(mhalf, u2l), _mm256_mul_pd(uh, ul));

    /* Plain FP64 degree-3..9 polynomial tail */
    __m256d u  = _mm256_add_pd(uh, ul);
    __m256d u2 = _mm256_mul_pd(u, u);
    __m256d p  = _mm256_set1_pd(1.0 / 9.0);
    p = _mm256_add_pd(_mm256_set1_pd(-0.125),     _mm256_mul_pd(u, p));
    p = _mm256_add_pd(_mm256_set1_pd(1.0 / 7.0),  _mm256_mul_pd(u, p));
    p = _mm256_add_pd(_mm256_set1_pd(-1.0 / 6.0), _mm256_mul_pd(u, p));
    p = _mm256_add_pd(_mm256_set1_pd(0.2),        _mm256_mul_pd(u, p));
    p = _mm256_add_pd(_mm256_set1_pd(-0.25),      _mm256_mul_pd(u, p));
    p = _mm256_add_pd(_mm256_set1_pd(1.0 / 3.0),  _mm256_mul_pd(u, p));
    p = _mm256_mul_pd(u, _mm256_mul_pd(u2, p));

    __m256d s1, e1, s2, e2, s3, e3, hi, r;
    nb_two_sum_avx2(_mm256_mul_pd(ve, _mm256_set1_pd(kCrLn2Hi)), vlh, &s1, &e1);
    nb_two_sum_avx2(s1, uh, &s2, &e2);
    nb_two_sum_avx2(s2, q2h, &s3, &e3);
    __m256d lo = _mm256_add_pd(
        _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ve, _mm256_set1_pd(kCrLn2Lo)), vll),
                      _mm256_add_pd(_mm256_add_pd(e1, e2), e3)),
        _mm256_add_pd(_mm256_add_pd(ul, q2l), p));
    nb_fast_two_sum_avx2(s3, lo, &hi, &r);

    __m256d eps = _mm256_add_pd(
        _mm256_mul_pd(_mm256_and_pd(hi, absMask), _mm256_set1_pd(0x1.0p-65)),
        _mm256_set1_pd(0x1.0p-100));
    __m256d up = _mm256_add_pd(hi, _mm256_add_pd(r, eps));
    __m256d dn = _mm256_add_pd(hi, _mm256_sub_pd(r, eps));
    __m256d ok = _mm256_and_pd(
        _mm256_and_pd(_mm256_cmp_pd(x, vMin, _CMP_GE_OQ), _mm256_cmp_pd(x, vMax, _CMP_LE_OQ)),
        _mm256_cmp_pd(up, dn, _CMP_EQ_OQ));
    int okMask = _mm256_movemask_pd(ok);
    if (mw_unlikely(okMask != 0xF))
    {
        double xs[4], hs[4];
        _mm256_storeu_pd(xs, x);
        _mm256_storeu_pd(hs, hi);
        for (int j = 0; j < 4; ++j)
        {
            if (!(okMask & (1 << j)))
                hs[j] = mw_log(xs[j]);
        }
        hi = _mm256_loadu_pd(hs);
    }
    return hi;
}

NB_EXT_AVX2_INLINE void nb_ext_lmc_4_core_avx2(
    const Potential* pot,
    __m256d px, __m256d py, __m256d pz,
    int lmcfunction,
    __m256d vLmcX, __m256d vLmcY, __m256d vLmcZ,
    __m256d vLmcMass, __m256d vLmcScale, __m256d vLmcScale2Sq,
    __m256d* ax_out, __m256d* ay_out, __m256d* az_out)
{
    const __m256d vLimit = _mm256_set1_pd(0.00390625); /* exact 2.0^-8 */
    __m256d px2 = _mm256_mul_pd(px, px);
    __m256d py2 = _mm256_mul_pd(py, py);
    __m256d pz2 = _mm256_mul_pd(pz, pz);
    __m256d posAbs = _mm256_sqrt_pd(_mm256_add_pd(_mm256_add_pd(px2, py2), pz2));
    __m256d leLim  = _mm256_cmp_pd(posAbs, vLimit, _CMP_LE_OQ);
    __m256d r      = _mm256_blendv_pd(posAbs, vLimit, leLim);

    __m256d ax = _mm256_setzero_pd();
    __m256d ay = _mm256_setzero_pd();
    __m256d az = _mm256_setzero_pd();

    /* Disk 1 */
    if (pot->disk.type == MiyamotoNagaiDisk)
    {
        __m256d va    = _mm256_set1_pd(pot->disk.scaleLength);
        __m256d vb2   = _mm256_set1_pd(pot->disk.scaleHeight * pot->disk.scaleHeight);
        __m256d vnegM = _mm256_set1_pd(-pot->disk.mass);
        __m256d zp    = _mm256_sqrt_pd(_mm256_add_pd(pz2, vb2));
        __m256d azp   = _mm256_add_pd(va, zp);
        __m256d rp    = _mm256_add_pd(_mm256_add_pd(px2, py2), _mm256_mul_pd(azp, azp));
        __m256d rth   = nb_cr_pow1p5_avx2(rp);
        ax = _mm256_div_pd(_mm256_mul_pd(vnegM, px), rth);
        ay = _mm256_div_pd(_mm256_mul_pd(vnegM, py), rth);
        az = _mm256_div_pd(_mm256_mul_pd(_mm256_mul_pd(vnegM, pz), azp), _mm256_mul_pd(zp, rth));
    }

    /* Disk 2 */
    if (pot->disk2.type == MiyamotoNagaiDisk)
    {
        __m256d va    = _mm256_set1_pd(pot->disk2.scaleLength);
        __m256d vb2   = _mm256_set1_pd(pot->disk2.scaleHeight * pot->disk2.scaleHeight);
        __m256d vnegM = _mm256_set1_pd(-pot->disk2.mass);
        __m256d zp    = _mm256_sqrt_pd(_mm256_add_pd(pz2, vb2));
        __m256d azp   = _mm256_add_pd(va, zp);
        __m256d rp    = _mm256_add_pd(_mm256_add_pd(px2, py2), _mm256_mul_pd(azp, azp));
        __m256d rth   = nb_cr_pow1p5_avx2(rp);
        ax = _mm256_add_pd(ax, _mm256_div_pd(_mm256_mul_pd(vnegM, px), rth));
        ay = _mm256_add_pd(ay, _mm256_div_pd(_mm256_mul_pd(vnegM, py), rth));
        az = _mm256_add_pd(az, _mm256_div_pd(_mm256_mul_pd(_mm256_mul_pd(vnegM, pz), azp), _mm256_mul_pd(zp, rth)));
    }

    /* Halo */
    if (pot->halo.type == LogarithmicHalo)
    {
        const double v0 = pot->halo.vhalo;
        const double q  = pot->halo.flattenZ;
        const double d  = pot->halo.scaleLength;
        __m256d vd2   = _mm256_set1_pd(d * d);
        __m256d vq    = _mm256_set1_pd(q);
        __m256d vq2   = _mm256_set1_pd(q * q);
        __m256d vnum  = _mm256_set1_pd((-2.0 * v0) * v0);
        __m256d zq    = _mm256_div_pd(pz, vq);
        __m256d denom = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vd2, px2), py2), _mm256_mul_pd(zq, zq));
        __m256d k     = _mm256_div_pd(vnum, denom);
        ax = _mm256_add_pd(ax, _mm256_mul_pd(k, px));
        ay = _mm256_add_pd(ay, _mm256_mul_pd(k, py));
        az = _mm256_add_pd(az, _mm256_div_pd(_mm256_mul_pd(k, pz), vq2));
    }
    else if (pot->halo.type == NFWMassHalo || pot->halo.type == NFWHalo)
    {
        const double a = pot->halo.scaleLength;
        const double M = (pot->halo.type == NFWMassHalo)
            ? pot->halo.mass
            : ((pot->halo.vhalo * pot->halo.vhalo) * a / 0.2162165954);
        __m256d va    = _mm256_set1_pd(a);
        __m256d vnegM = _mm256_set1_pd(-M);
        __m256d vOne  = _mm256_set1_pd(1.0);
        __m256d ar    = _mm256_add_pd(va, r);
        __m256d lval  = nb_cr_log_avx2(_mm256_div_pd(ar, va));
        __m256d c     = _mm256_mul_pd(
            _mm256_div_pd(vnegM, _mm256_mul_pd(r, r)),
            _mm256_sub_pd(_mm256_div_pd(lval, r), _mm256_div_pd(vOne, ar)));
        ax = _mm256_add_pd(ax, _mm256_mul_pd(c, px));
        ay = _mm256_add_pd(ay, _mm256_mul_pd(c, py));
        az = _mm256_add_pd(az, _mm256_mul_pd(c, pz));
    }
    else if (pot->halo.type == TriaxialHalo)
    {
        const double qzs      = pot->halo.flattenZ * pot->halo.flattenZ;
        const double rhalosqr = pot->halo.scaleLength * pot->halo.scaleLength;
        const double mvsqr    = -(pot->halo.vhalo * pot->halo.vhalo);
        __m256d vqzs  = _mm256_set1_pd(qzs);
        __m256d vrh2  = _mm256_set1_pd(rhalosqr);
        __m256d vmv   = _mm256_set1_pd(mvsqr);
        __m256d vc1   = _mm256_set1_pd(pot->halo.c1);
        __m256d vc2   = _mm256_set1_pd(pot->halo.c2);
        __m256d vc3   = _mm256_set1_pd(pot->halo.c3);
        __m256d v2c1  = _mm256_set1_pd(2.0 * pot->halo.c1);
        __m256d v2c2  = _mm256_set1_pd(2.0 * pot->halo.c2);
        __m256d v2mv  = _mm256_set1_pd(2.0 * mvsqr);
        __m256d arst  = _mm256_add_pd(
            _mm256_add_pd(_mm256_add_pd(vrh2, _mm256_mul_pd(vc1, px2)),
                          _mm256_mul_pd(_mm256_mul_pd(vc3, px), py)),
            _mm256_mul_pd(vc2, py2));
        __m256d arst2 = _mm256_add_pd(_mm256_div_pd(pz2, vqzs), arst);
        ax = _mm256_add_pd(ax, _mm256_div_pd(_mm256_mul_pd(vmv, _mm256_add_pd(_mm256_mul_pd(v2c1, px), _mm256_mul_pd(vc3, py))), arst2));
        ay = _mm256_add_pd(ay, _mm256_div_pd(_mm256_mul_pd(vmv, _mm256_add_pd(_mm256_mul_pd(v2c2, py), _mm256_mul_pd(vc3, px))), arst2));
        az = _mm256_add_pd(az, _mm256_div_pd(_mm256_mul_pd(v2mv, pz), _mm256_add_pd(_mm256_mul_pd(vqzs, arst), pz2)));
    }

    /* Bulge */
    if (pot->sphere[0].type == HernquistSpherical)
    {
        __m256d vsc   = _mm256_set1_pd(pot->sphere[0].scale);
        __m256d vnegM = _mm256_set1_pd(-pot->sphere[0].mass);
        __m256d tmp   = _mm256_add_pd(vsc, r);
        __m256d s     = _mm256_div_pd(vnegM, _mm256_mul_pd(r, _mm256_mul_pd(tmp, tmp)));
        ax = _mm256_add_pd(ax, _mm256_mul_pd(s, px));
        ay = _mm256_add_pd(ay, _mm256_mul_pd(s, py));
        az = _mm256_add_pd(az, _mm256_mul_pd(s, pz));
    }
    else if (pot->sphere[0].type == PlummerSpherical)
    {
        __m256d vsc2  = _mm256_set1_pd(pot->sphere[0].scale * pot->sphere[0].scale);
        __m256d vnegM = _mm256_set1_pd(-pot->sphere[0].mass);
        __m256d tmp   = _mm256_sqrt_pd(_mm256_add_pd(vsc2, _mm256_mul_pd(r, r)));
        __m256d s     = _mm256_div_pd(vnegM, nb_cr_pow3_avx2(tmp));
        ax = _mm256_add_pd(ax, _mm256_mul_pd(s, px));
        ay = _mm256_add_pd(ay, _mm256_mul_pd(s, py));
        az = _mm256_add_pd(az, _mm256_mul_pd(s, pz));
    }

    /* LMC */
    __m256d vx   = _mm256_sub_pd(vLmcX, px);
    __m256d vy   = _mm256_sub_pd(vLmcY, py);
    __m256d vz   = _mm256_sub_pd(vLmcZ, pz);
    __m256d dist = _mm256_sqrt_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vx, vx), _mm256_mul_pd(vy, vy)), _mm256_mul_pd(vz, vz)));
    __m256d ls;
    if (lmcfunction == 1)
    {
        __m256d tmp = _mm256_sqrt_pd(_mm256_add_pd(vLmcScale2Sq, _mm256_mul_pd(dist, dist)));
        ls = _mm256_div_pd(vLmcMass, nb_cr_pow3_avx2(tmp));
    }
    else /* lmcfunction == 2: Hernquist */
    {
        __m256d sd  = _mm256_add_pd(vLmcScale, dist);
        __m256d tmp = _mm256_mul_pd(sd, sd);
        ls = _mm256_div_pd(vLmcMass, _mm256_mul_pd(tmp, dist));
    }

    *ax_out = _mm256_add_pd(ax, _mm256_mul_pd(vx, ls));
    *ay_out = _mm256_add_pd(ay, _mm256_mul_pd(vy, ls));
    *az_out = _mm256_add_pd(az, _mm256_mul_pd(vz, ls));
}

NB_EXT_AVX2_ENTRY void nbExtAndLmcAccel4_avx2_entry(
    const Potential* pot,
    const mwvector pos[4],
    int lmcfunction,
    mwvector LMCx,
    real lmcmass,
    real lmcscale,
    mwvector out[4])
{
    __m256d px = _mm256_set_pd(pos[3].x, pos[2].x, pos[1].x, pos[0].x);
    __m256d py = _mm256_set_pd(pos[3].y, pos[2].y, pos[1].y, pos[0].y);
    __m256d pz = _mm256_set_pd(pos[3].z, pos[2].z, pos[1].z, pos[0].z);

    __m256d ax, ay, az;
    nb_ext_lmc_4_core_avx2(
        pot, px, py, pz, lmcfunction,
        _mm256_set1_pd(LMCx.x), _mm256_set1_pd(LMCx.y), _mm256_set1_pd(LMCx.z),
        _mm256_set1_pd(lmcmass), _mm256_set1_pd(lmcscale), _mm256_set1_pd(lmcscale * lmcscale),
        &ax, &ay, &az);

    double ox[4], oy[4], oz[4];
    _mm256_storeu_pd(ox, ax);
    _mm256_storeu_pd(oy, ay);
    _mm256_storeu_pd(oz, az);
    for (int j = 0; j < 4; ++j)
    {
        out[j].x = ox[j];
        out[j].y = oy[j];
        out[j].z = oz[j];
        out[j].w = 0.0;
    }
}

NB_EXT_AVX2_ENTRY void nbExtAndLmcAccelBatch_avx2_entry(
    const Potential* pot,
    const Body* bodies,
    int nbody,
    int lmcfunction,
    mwvector LMCx,
    real lmcmass,
    real lmcscale,
    mwvector* out)
{
    const __m256d vLmcX       = _mm256_set1_pd(LMCx.x);
    const __m256d vLmcY       = _mm256_set1_pd(LMCx.y);
    const __m256d vLmcZ       = _mm256_set1_pd(LMCx.z);
    const __m256d vLmcMass    = _mm256_set1_pd(lmcmass);
    const __m256d vLmcScale   = _mm256_set1_pd(lmcscale);
    const __m256d vLmcScaleSq = _mm256_set1_pd(lmcscale * lmcscale);

    int i = 0;
    for (; i + 3 < nbody; i += 4)
    {
        const mwvector p0 = Pos(&bodies[i]);
        const mwvector p1 = Pos(&bodies[i + 1]);
        const mwvector p2 = Pos(&bodies[i + 2]);
        const mwvector p3 = Pos(&bodies[i + 3]);

        __m256d px = _mm256_set_pd(p3.x, p2.x, p1.x, p0.x);
        __m256d py = _mm256_set_pd(p3.y, p2.y, p1.y, p0.y);
        __m256d pz = _mm256_set_pd(p3.z, p2.z, p1.z, p0.z);

        __m256d ax, ay, az;
        nb_ext_lmc_4_core_avx2(
            pot, px, py, pz, lmcfunction,
            vLmcX, vLmcY, vLmcZ, vLmcMass, vLmcScale, vLmcScaleSq,
            &ax, &ay, &az);

        double ox[4], oy[4], oz[4];
        _mm256_storeu_pd(ox, ax);
        _mm256_storeu_pd(oy, ay);
        _mm256_storeu_pd(oz, az);
        for (int j = 0; j < 4; ++j)
        {
            out[i + j].x = ox[j];
            out[i + j].y = oy[j];
            out[i + j].z = oz[j];
            out[i + j].w = 0.0;
        }
    }
}

#endif /* NB_HAVE_EXT_AVX2 */

int nbExtAndLmcSupportsAvx2(const Potential* pot, int lmcfunction)
{
#ifdef NB_HAVE_EXT_AVX2
    if (!nbCpuUseAvx2())
        return 0;
    if (pot->disk.type != MiyamotoNagaiDisk && pot->disk.type != NoDisk)
        return 0;
    if (pot->disk2.type != NoDisk && pot->disk2.type != MiyamotoNagaiDisk)
        return 0;
    if (pot->halo.type != LogarithmicHalo &&
        pot->halo.type != NFWMassHalo &&
        pot->halo.type != NFWHalo &&
        pot->halo.type != TriaxialHalo &&
        pot->halo.type != NoHalo)
        return 0;
    if (pot->sphere[0].type != HernquistSpherical &&
        pot->sphere[0].type != PlummerSpherical &&
        pot->sphere[0].type != NoSpherical)
        return 0;
    if (lmcfunction != 1 && lmcfunction != 2)
        return 0;
    return 1;
#else
    (void) pot;
    (void) lmcfunction;
    return 0;
#endif
}

void nbExtAndLmcAccel4(const Potential* pot, const mwvector pos[4], real time,
                       int lmcfunction, mwvector LMCx, real lmcmass, real lmcscale, real lmcscale2,
                       mwvector out[4])
{
#ifdef NB_HAVE_EXT_AVX2
    if (nbExtAndLmcSupportsAvx2(pot, lmcfunction))
    {
        nbExtAndLmcAccel4_avx2_entry(pot, pos, lmcfunction, LMCx, lmcmass, lmcscale, out);
        return;
    }
#endif
    for (int j = 0; j < 4; ++j)
    {
        out[j] = mw_addv(
            nbExtAcceleration(pot, pos[j], time),
            LMCAcceleration(lmcfunction, pos[j], LMCx, lmcmass, lmcscale, lmcscale2));
    }
}

void nbExtAndLmcAccelBatch(const Potential* pot, const Body* bodies, int nbody, real time,
                           int lmcfunction, mwvector LMCx, real lmcmass, real lmcscale, real lmcscale2,
                           mwvector* out)
{
    int i = 0;
#ifdef NB_HAVE_EXT_AVX2
    if (nbExtAndLmcSupportsAvx2(pot, lmcfunction))
    {
        int n4 = nbody & ~3;
        if (n4 > 0)
            nbExtAndLmcAccelBatch_avx2_entry(pot, bodies, n4, lmcfunction, LMCx, lmcmass, lmcscale, out);
        i = n4;
    }
#endif
    for (; i < nbody; ++i)
    {
        const mwvector p = Pos(&bodies[i]);
        out[i] = mw_addv(
            nbExtAcceleration(pot, p, time),
            LMCAcceleration(lmcfunction, p, LMCx, lmcmass, lmcscale, lmcscale2));
    }
}


