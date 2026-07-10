/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1878
 * Dataset record id: teacher::codenet_43383f73c9dad0e9_variant_a::grounded_direct_v1
 * sample_id: codenet_43383f73c9dad0e9_variant_a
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
long long reduce_tail_blocks(const int *arr, int n, int right, int stride, int threshold)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (right >= n) {
        right = n - 1;
    }
    if (right < 0) {
        return 0;
    }

    long long acc = 0;
    int idx = right;
    int parity = 0;

    while (idx >= 0) {
        int x = *(arr + idx);
        if (x >= threshold) {
            acc += (long long)(x - threshold) * (idx + 1);
        } else if ((parity & 1) == 0) {
            acc += (long long)x;
        } else {
            acc -= (long long)(threshold - x);
        }

        int jump = ((idx + 1) & -(idx + 1)) * stride;
        if (jump <= 0) {
            jump = stride;
        }
        idx -= jump;
        parity++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_tail_blocks(const int *arr, int n, int right, int stride, int threshold)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (right >= n) {
        right = n - 1;
    }
    if (right < 0) {
        return 0;
    }

    enum { CHUNK = 256 };
    int idx = right;
    int parity = 0;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)CHUNK);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int32_t idx_buf[CHUNK];
    int32_t x_buf[CHUNK];

    while (idx >= 0) {
        int fill = 0;
        int local_idx = idx;
        int local_parity = parity;
        int parity_start = parity;

        while (local_idx >= 0 && fill < CHUNK) {
            idx_buf[fill] = local_idx;
            x_buf[fill] = *(arr + local_idx);
            ++fill;

            int jump = ((local_idx + 1) & -(local_idx + 1)) * stride;
            if (jump <= 0) {
                jump = stride;
            }
            local_idx -= jump;
            local_parity++;
        }

        size_t pos = 0;
        while (pos < (size_t)fill) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)fill - pos);

            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x_buf + pos), vl);
            vint32m1_t vidx = __riscv_vle32_v_i32m1((const int32_t *)(idx_buf + pos), vl);

            vuint32m1_t vseq = __riscv_vid_v_u32m1(vl);
            uint32_t parity_base = (uint32_t)(parity_start + (int)pos);
            vuint32m1_t vpar = __riscv_vadd_vx_u32m1(vseq, parity_base, vl);
            vuint32m1_t vand1 = __riscv_vand_vx_u32m1(vpar, 1u, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vand1, 0u, vl);

            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vx, threshold, vl);

            vint64m2_t x64 = __riscv_vwadd_vx_i64m2(vx, 0, vl);
            vint64m2_t term = x64;
            term = __riscv_vadd_vx_i64m2_m(m_odd, term, (int64_t)(-(int64_t)threshold), vl);

            vint64m2_t diff = __riscv_vsub_vx_i64m2(x64, (int64_t)threshold, vl);
            vint64m2_t idx1 = __riscv_vwadd_vx_i64m2(vidx, 1, vl);
            vint64m2_t mul = __riscv_vmul_vv_i64m2(diff, idx1, vl);

            vint64m2_t delta = __riscv_vsub_vv_i64m2(mul, term, vl);
            term = __riscv_vadd_vv_i64m2_m(m_ge, term, delta, vl);

            vacc = __riscv_vadd_vv_i64m2(vacc, term, vl);
            pos += vl;
        }

        idx = local_idx;
        parity = local_parity;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);

    int64_t out = 0;
    size_t vl1 = __riscv_vsetvl_e64m1(1);
    __riscv_vse64_v_i64m1(&out, red, vl1);
    return (long long)out;
}
