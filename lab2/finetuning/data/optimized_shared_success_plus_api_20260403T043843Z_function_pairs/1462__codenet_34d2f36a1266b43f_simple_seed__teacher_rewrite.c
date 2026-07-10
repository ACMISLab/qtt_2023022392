/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1462
 * Dataset record id: teacher::codenet_34d2f36a1266b43f_simple_seed::grounded_direct_v1
 * sample_id: codenet_34d2f36a1266b43f_simple_seed
 * split: train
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
void codenet_simple_seed_fp_v1(float *restrict y, int *restrict res_out, const float *restrict x, long long N, long long K) {
    for (long long i = 1; i <= N; i++) {
        int res = 0;
        long long hako = i;
        while (hako < K) {
            hako *= 2;
            res++;
        }

        double keisan = 1.0;

        long long idx = i - 1;
        y[idx] = x[idx] * (float)keisan;
        res_out[idx] = res;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(float *restrict y, int *restrict res_out, const float *restrict x, long long N, long long K)
{
    if (N <= 0) return;

    long long idx = 0;
    while (idx < N) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(N - idx));

        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + idx, vl);
        __riscv_vse32_v_f32m1(y + idx, vx, vl);

        vuint64m1_t vidx = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vi_u = __riscv_vadd_vx_u64m1(vidx, (unsigned long long)(idx + 1), vl);
        vint64m1_t vhako = __riscv_vreinterpret_v_u64m1_i64m1(vi_u);
        vint32mf2_t vres = __riscv_vmv_v_x_i32mf2(0, vl);

        for (;;) {
            vbool64_t m = __riscv_vmslt_vx_i64m1_b64(vhako, K, vl);
            if (__riscv_vcpop_m_b64(m, vl) == 0) break;
            vhako = __riscv_vadd_vv_i64m1_m(m, vhako, vhako, vl);
            vres = __riscv_vadd_vx_i32mf2_m(m, vres, 1, vl);
        }

        __riscv_vse32_v_i32mf2(res_out + idx, vres, vl);
        idx += (long long)vl;
    }
}
