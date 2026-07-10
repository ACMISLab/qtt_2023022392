/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3649
 * Dataset record id: teacher::codenet_8be36e670d129c9a_variant_a::grounded_direct_v1
 * sample_id: codenet_8be36e670d129c9a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int count_nonzero_stride_runs(const char *num, int n, int stride, int min_run, int *run_groups) {
    int count = 0;
    int run = 0;
    int groups = 0;

    if (num == 0 || n <= 0) {
        if (run_groups) {
            *run_groups = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (min_run < 1) {
        min_run = 1;
    }

    for (int i = 0; i < n; i += stride) {
        char c = num[i];
        if (c != '0') {
            count++;
            run++;
            if (run == min_run) {
                groups++;
            }
        } else {
            if (run > min_run) {
                groups += (run - min_run) / min_run;
            }
            run = 0;
        }
    }

    if (run > min_run) {
        groups += (run - min_run) / min_run;
    }

    if (run_groups) {
        *run_groups = groups;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_nonzero_stride_runs(const char *num, int n, int stride, int min_run, int *run_groups)
{
    int count = 0;
    int run = 0;
    int groups = 0;

    if (num == 0 || n <= 0) {
        if (run_groups) {
            *run_groups = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (min_run < 1) {
        min_run = 1;
    }

    const int steps = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride;
    int step = 0;

    while (step < steps) {
        const size_t vl = __riscv_vsetvl_e8m1((size_t)(steps - step));
        const uint8_t *base = (const uint8_t *)(num + (ptrdiff_t)step * byte_stride);
        const vuint8m1_t vbytes = __riscv_vlse8_v_u8m1(base, byte_stride, vl);

        vbool8_t m_zero = __riscv_vmseq_vx_u8m1_b8(vbytes, (uint8_t)'0', vl);
        const size_t zeros = __riscv_vcpop_m_b8(m_zero, vl);
        count += (int)vl - (int)zeros;

        long prev_zero = -1;
        if (zeros) {
            const vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
            while (1) {
                const long z = __riscv_vfirst_m_b8(m_zero, vl);
                if (z < 0) {
                    break;
                }
                run += (int)(z - prev_zero - 1);
                groups += run / min_run;
                run = 0;
                prev_zero = z;

                const vbool8_t m_after =
                    __riscv_vmsgtu_vx_u8m1_b8(vid, (uint8_t)z, vl);
                m_zero = __riscv_vmand_mm_b8(m_zero, m_after, vl);
            }
        }
        run += (int)vl - (int)(prev_zero + 1);
        step += (int)vl;
    }

    groups += run / min_run;

    if (run_groups) {
        *run_groups = groups;
    }

    return count;
}
