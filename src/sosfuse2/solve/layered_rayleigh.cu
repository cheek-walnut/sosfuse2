// Successive orders of scattering for a conservative Rayleigh gas. Distances
// are in km; extinction jumps at the supplied spherical shell surfaces.
#ifdef __CUDACC__
#define LOCAL __device__ __forceinline__
#else
#include <cmath>
#define LOCAL inline
#endif

struct Quad { float x, y, z, w; };
static constexpr float phase_factor = 0.1193662073189215f;  // 3/(8*pi)

// The telescoping jump representation sums the lengths inside homogeneous
// balls, including both sides of each sphere crossed by an inward solar ray.
LOCAL float sunlight(float radius, float h, float mu, const float *edge,
                     const float *jump, int shells) {
    const float along = (radius + h) * mu;
    if (mu < 0 && along * along >= h * (2 * radius + h)) return 0.f;
    float tau = 0;
    for (int i = 0; i < shells; ++i) {
        const float delta = (edge[i+1] - h) * (2 * radius + edge[i+1] + h);
        const float disc = along * along + delta;
        if (disc <= 0 || (mu >= 0 && delta <= 0)) continue;
        const float chord = sqrtf(disc);
        const float length = delta < 0 ? 2*chord :
                             mu < 0 ? chord-along : delta/(chord+along);
        tau += jump[i]*length;
    }
    return expf(-tau);
}

LOCAL int bracket(const float *grid, int count, float x) {
    int lo = 0, hi = count - 1;
    while (hi-lo > 1) {
        int m = (lo+hi)/2;
        if (grid[m] <= x) lo = m; else hi = m;
    }
    return lo;
}

// At each grid node (x,y,z,w) stores normalized xx, yy, xz and log(trace).
// Positive trace is interpolated in log space separately from polarization.
LOCAL Quad interpolate(const Quad *field, const float *chi, int nc,
                       float height_index, float theta) {
    const int ih = (int)height_index, ic = bracket(chi, nc, theta);
    const float a = height_index-ih;
    const float b = fminf(1.f,fmaxf(0.f,(theta-chi[ic])/(chi[ic+1]-chi[ic])));
    const int cell = ih*nc+ic;
    const Quad corner[] = {field[cell],field[cell+1],field[cell+nc],field[cell+nc+1]};
    const float w[] = {(1-a)*(1-b),(1-a)*b,a*(1-b),a*b};
    bool positive = true;
    for (int k=0;k<4;++k) positive = positive && corner[k].w > -1e20f;
    float xx=0, yy=0, xz=0, trace=0;
    for (int k=0;k<4;++k) {
        float v = positive ? w[k] : w[k]*expf(corner[k].w);
        xx += v*corner[k].x;
        yy += v*corner[k].y;
        xz += v*corner[k].z;
        trace += positive ? w[k]*corner[k].w : v;
    }
    if (positive) {
        trace=expf(trace);
        xx *= trace; yy *= trace; xz *= trace;
    }
    return {xx, yy, trace-xx-yy, xz};
}

// Integrate in two transverse polarization axes. e_theta and e_phi are
// constant along this straight ray. The emitting tensor is axisymmetric in
// the local solar meridian and is rotated at every scattering location.
LOCAL Quad ray(bool direct, int ray_id, int ic, int az, const Quad *samples,
               const int *off, const float *mu_grid, const float *w_mu,
               const float *azimuth, const float *cs, const float *heights,
               const float *chi, int nc, const Quad *field, const float *edge,
               const float *jump, int shells, float radius, float mix) {
    const float mu=mu_grid[ray_id], st=sqrtf(fmaxf(0.f,1.f-mu*mu));
    const float ca=azimuth[2*az], sa=azimuth[2*az+1];
    const float sc=cs[2*ic], cc=cs[2*ic+1];
    const float sun_plane=sc*ca, sun_phi=-sc*sa;
    float A=0, B=0, C=0, beam=0;
    for (int j=off[ray_id];j<off[ray_id+1];++j) {
        const Quad q=samples[j];  // sin/cos of central angle, fractional height index, weighted d-tau
        const float sun_up = q.x*sun_plane + q.y*cc;
        if (direct) {
            const int ih=(int)q.z;
            const float h=heights[ih]+(q.z-ih)*(heights[ih+1]-heights[ih]);
            beam += q.w*sunlight(radius,h,sun_up,edge,jump,shells);
            continue;
        }
        const float sun_tangent = q.y*sun_plane-q.x*cc;
        const float sin_chi=hypotf(sun_tangent,sun_phi);
        const Quad J=interpolate(field,chi,nc,q.z,atan2f(sin_chi,sun_up));
        const float ct=sin_chi>1e-9f ? sun_tangent/sin_chi : 1.f;
        const float s=sin_chi>1e-9f ? sun_phi/sin_chi : 0.f;
        const float tangent_theta=q.y*mu+q.x*st, up_theta=q.x*mu-q.y*st;
        const float ex_theta=ct*tangent_theta, ey_theta=-s*tangent_theta;
        const float iso=(1.f-mix)*(J.x+J.y+J.z)/3.f;
        A += q.w*(mix*(ex_theta*ex_theta*J.x+ey_theta*ey_theta*J.y+
                        up_theta*up_theta*J.z+2*ex_theta*up_theta*J.w)+iso);
        B += q.w*(mix*(s*s*J.x+ct*ct*J.y)+iso);
        C += q.w*mix*(ex_theta*s*J.x+ey_theta*ct*J.y+up_theta*s*J.w);
    }
    if (direct) {
        const float sun_theta=mu*sun_plane-st*cc;
        const float amp=beam*phase_factor;
        A=amp*(mix*.5f*(1-sun_theta*sun_theta)+(1-mix)/3);
        B=amp*(mix*.5f*(1-sun_phi*sun_phi)+(1-mix)/3);
        C=amp*(-.5f*mix*sun_theta*sun_phi);
    }
    const float x=mu*ca,y=mu*sa,z=-st;
    const float weight=phase_factor*w_mu[ray_id];  // includes azimuth weight
    return {weight*(x*x*A+sa*sa*B-2*x*sa*C),
            weight*(y*y*A+ca*ca*B+2*y*ca*C),
            weight*z*z*A,weight*z*(x*A-sa*C)};
}

#ifdef __CUDACC__
extern "C" __global__ void layered_transport(
    int first_ray, int direct, const Quad *samples, const int *off, const float *mu,
    const float *w_mu, const float *azimuth, int nphi, const float *cs,
    const float *heights, const float *chi, int nc, const Quad *field,
    const float *edge, const float *jump, int shells, float radius, float mix, Quad *out) {
    const int i=first_ray+blockIdx.x, ic=blockIdx.y, lane=threadIdx.x;
    Quad v={0,0,0,0};
    for (int az=lane;az<nphi;az+=blockDim.x) {
        const Quad q=ray(direct,i,ic,az,samples,off,mu,w_mu,azimuth,cs,
                         heights,chi,nc,field,edge,jump,shells,radius,mix);
        v.x+=q.x; v.y+=q.y; v.z+=q.z; v.w+=q.w;
    }
    for (int delta=16;delta;delta/=2) {
        v.x+=__shfl_down_sync(0xffffffff,v.x,delta);
        v.y+=__shfl_down_sync(0xffffffff,v.y,delta);
        v.z+=__shfl_down_sync(0xffffffff,v.z,delta);
        v.w+=__shfl_down_sync(0xffffffff,v.w,delta);
    }
    __shared__ Quad first[2];
    if ((lane&31)==0) first[lane/32]=v;
    __syncthreads();
    if (lane==0) {
        if (blockDim.x==64) {
            v.x+=first[1].x; v.y+=first[1].y; v.z+=first[1].z; v.w+=first[1].w;
        }
        out[i*nc+ic]=v;
    }
}
#endif
