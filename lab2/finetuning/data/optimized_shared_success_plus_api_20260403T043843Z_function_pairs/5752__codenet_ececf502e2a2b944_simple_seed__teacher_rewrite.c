/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5752
 * Dataset record id: teacher::codenet_ececf502e2a2b944_simple_seed::grounded_direct_v1
 * sample_id: codenet_ececf502e2a2b944_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void simple_seed_fp(int n, const float *arr, float *pre){
    if(n<=0) return;
    for(int i=0;i<=n;i++) pre[i]=0.0f;
    for(int i=0;i<n;i++){
        float r=arr[i];
        r=(r<0.0f)?-r:r;
        float fi=(float)i;
        int x=(int)(fi-0.5f-r);
        int y=(int)(fi+0.5f+r);
        x=(x<0)?0:x;
        x=(x>=n)?(n-1):x;
        y=(y<0)?0:y;
        y=(y>=n)?(n-1):y;
        pre[x]+=1.0f;
        pre[y+1]-=1.0f;
    }
    float run=0.0f;
    for(int i=0;i<n;i++){
        run+=pre[i];
        pre[i]=run;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_fp(int n, const float *arr, float *pre)
{
    if (n <= 0) return;

    int m = n + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int i = 0; i < m;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        __riscv_vse32_v_f32m1(pre + i, vzero, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; i++) {
        float r = arr[i];
        r = (r < 0.0f) ? -r : r;
        float fi = (float)i;
        int x = (int)(fi - 0.5f - r);
        int y = (int)(fi + 0.5f + r);
        x = (x < 0) ? 0 : x;
        x = (x >= n) ? (n - 1) : x;
        y = (y < 0) ? 0 : y;
        y = (y >= n) ? (n - 1) : y;
        pre[x] += 1.0f;
        pre[y + 1] -= 1.0f;
    }

    float run = 0.0f;
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(pre + i, vl);

        vfloat32m1_t vscan = v;
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vfloat32m1_t vsh = __riscv_vslideup_vx_f32m1(vzero, vscan, offset, vl);
            vscan = __riscv_vfadd_vv_f32m1(vscan, vsh, vl);
        }
        vscan = __riscv_vfadd_vf_f32m1(vscan, run, vl);
        __riscv_vse32_v_f32m1(pre + i, vscan, vl);
        run = pre[i + (int)vl - 1];
        i += (int)vl;
    }
}
