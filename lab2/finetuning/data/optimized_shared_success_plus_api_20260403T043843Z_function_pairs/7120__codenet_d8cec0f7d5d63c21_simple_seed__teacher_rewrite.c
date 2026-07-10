/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7120
 * Dataset record id: teacher::codenet_d8cec0f7d5d63c21_simple_seed::grounded_direct_v1
 * sample_id: codenet_d8cec0f7d5d63c21_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
double cal(long long x, const float *restrict in, float *restrict out, int n){
    long long y=10,len=1,sum=0,ret=x;
    while(y<=x)y=(y<<1)+(y<<3),++len;
    while(len--){
        y/=10;
        sum+=x/y;
        x%=y;
    }
    double ratio = sum ? (ret*1.0/(double)sum) : 0.0;
    float scale = (float)ratio;
    for(int i=0;i<n;++i) out[i]=in[i]*scale;
    return ratio;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double cal(long long x, const float *restrict in, float *restrict out, int n) {
    long long y = 10, len = 1, sum = 0, ret = x;
    while (y <= x) {
        y = (y << 1) + (y << 3);
        ++len;
    }
    while (len--) {
        y /= 10;
        sum += x / y;
        x %= y;
    }

    double ratio = sum ? ((double)ret / (double)sum) : 0.0;
    float scale = (float)ratio;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vin, scale, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);
        i += (int)vl;
    }

    return ratio;
}
