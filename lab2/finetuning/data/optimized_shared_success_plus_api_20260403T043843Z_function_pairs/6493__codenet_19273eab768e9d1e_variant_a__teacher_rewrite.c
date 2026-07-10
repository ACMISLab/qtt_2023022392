/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6493
 * Dataset record id: teacher::codenet_19273eab768e9d1e_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_19273eab768e9d1e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
long long reduce_unstable_strides(const int *x, int n, int max_step, unsigned char *mark) {
    if (n <= 0) {
        return 0;
    }
    if (max_step < 1) {
        max_step = 1;
    }
    if (max_step > n - 1) {
        max_step = n - 1;
    }

    for (int i = 0; i < n; ++i) {
        mark[i] = 0;
    }

    for (int step = 1; step <= max_step; ++step) {
        int drops = 0;
        int samples = 0;

        for (int i = step; i < n; i += step) {
            const int *cur = x + i;
            const int *prev = x + (i - step);
            if (*cur < *prev) {
                ++drops;
            }
            ++samples;
        }

        if (samples > 0 && drops * 3 >= samples) {
            for (int i = step; i < n; i += step) {
                mark[i] = 1;
            }
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        if (mark[i] == 0) {
            sum += x[i];
        } else if ((i & 1) == 0 && x[i] > 0) {
            sum += x[i] / 2;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_unstable_strides(const int *x, int n, int max_step, unsigned char *mark)
{
    if (n <= 0) {
        return 0;
    }
    if (max_step < 1) {
        max_step = 1;
    }
    if (max_step > n - 1) {
        max_step = n - 1;
    }

    for (int i = 0; i < n; ++i) {
        mark[i] = 0;
    }

    for (int step = 1; step <= max_step; ++step) {
        int drops = 0;
        int samples = 0;

        for (int i = step; i < n; i += step) {
            if (x[i] < x[i - step]) {
                ++drops;
            }
            ++samples;
        }

        if (samples > 0 && drops * 3 >= samples) {
            for (int j = step; j < n; j += step) {
                mark[j] = 1;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1(x + i, vl);
        vuint8mf4_t vmark8 = __riscv_vle8_v_u8mf4(mark + i, vl);
        vuint32m1_t vmark32 = __riscv_vzext_vf4_u32m1(vmark8, vl);

        vbool32_t munmarked = __riscv_vmseq_vx_u32m1_b32(vmark32, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (unsigned)i, vl);
        vuint32m1_t vidx1 = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vidx1, 0, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vx, 0, vl);
        vbool32_t mmarked = __riscv_vmsne_vx_u32m1_b32(vmark32, 0, vl);

        vbool32_t mhalf = __riscv_vmand_mm_b32(mmarked, meven, vl);
        mhalf = __riscv_vmand_mm_b32(mhalf, mpos, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, vx, munmarked, vl);

        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vx, 1, vl);
        vint32m1_t vhalf_contrib = __riscv_vmerge_vvm_i32m1(vzero, vhalf, mhalf, vl);
        vcontrib = __riscv_vadd_vv_i32m1(vcontrib, vhalf_contrib, vl);

        vint64m2_t vcontrib64 = __riscv_vwcvt_x_x_v_i64m2(vcontrib, vl);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vcontrib64, vl);

        i += (int)vl;
    }

    vint64m1_t vred0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vred0, vlmax);
    int64_t sum64 = 0;
    __riscv_vse64_v_i64m1(&sum64, vred, 1);
    return (long long)sum64;
}
