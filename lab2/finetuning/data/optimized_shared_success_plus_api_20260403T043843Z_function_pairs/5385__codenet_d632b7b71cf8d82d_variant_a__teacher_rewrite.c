/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5385
 * Dataset record id: teacher::codenet_d632b7b71cf8d82d_variant_a::grounded_direct_v1
 * sample_id: codenet_d632b7b71cf8d82d_variant_a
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
long long periodic_prune_reduce(const int *data, int n, int stride, int max_step, unsigned char *mask) {
    if (data == 0 || mask == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (max_step < 2) {
        max_step = 2;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    for (int step = 2; step <= max_step && step < n; ++step) {
        int weak_hits = 0;
        for (int idx = step; idx < n; idx += step) {
            int cur = data[idx * stride];
            int prev = data[(idx - step) * stride];

            if (cur <= prev) {
                ++weak_hits;
                if (weak_hits * 2 >= step) {
                    mask[idx] = 0;
                }
            } else if (weak_hits > 0) {
                --weak_hits;
            }
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        if (!mask[i]) {
            continue;
        }

        int v = data[i * stride];
        if ((i & 1) == 0) {
            sum += v;
        } else if (v > 0) {
            sum += (long long)v * (i % 5 + 1);
        } else {
            sum -= (long long)(-v);
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long periodic_prune_reduce(const int *data, int n, int stride, int max_step, unsigned char *mask)
{
    if (data == 0 || mask == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (max_step < 2) {
        max_step = 2;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    for (int step = 2; step <= max_step && step < n; ++step) {
        int weak_hits = 0;
        ptrdiff_t step_off = (ptrdiff_t)step * (ptrdiff_t)stride;
        const int *prevp = data;
        const int *curp = data + step_off;

        for (int idx = step; idx < n; idx += step) {
            int cur = *curp;
            int prev = *prevp;

            if (cur <= prev) {
                ++weak_hits;
                if (weak_hits * 2 >= step) {
                    mask[idx] = 0;
                }
            } else if (weak_hits > 0) {
                --weak_hits;
            }

            prevp += step_off;
            curp += step_off;
        }
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);

    int i = 0;
    const ptrdiff_t data_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vuint8mf8_t m8 = __riscv_vle8_v_u8mf8(mask + i, vl);
        vbool64_t minclude = __riscv_vmsne_vx_u8mf8_b64(m8, 0, vl);

        vint32mf2_t v32 = __riscv_vlse32_v_i32mf2(data + (ptrdiff_t)i * (ptrdiff_t)stride, data_byte_stride, vl);
        vbool64_t mpos = __riscv_vmsgt_vx_i32mf2_b64(v32, 0, vl);

        vuint32mf2_t vid = __riscv_vid_v_u32mf2(vl);
        vuint32mf2_t idx = __riscv_vadd_vx_u32mf2(vid, (uint32_t)i, vl);
        vuint32mf2_t lsb = __riscv_vand_vx_u32mf2(idx, 1, vl);
        vbool64_t modd = __riscv_vmsne_vx_u32mf2_b64(lsb, 0, vl);
        vbool64_t mmul = __riscv_vmand_mm_b64(modd, mpos, vl);
        mmul = __riscv_vmand_mm_b64(mmul, minclude, vl);

        vuint32mf2_t rem = __riscv_vremu_vx_u32mf2(idx, 5, vl);
        vuint32mf2_t factor_u32 = __riscv_vadd_vx_u32mf2(rem, 1, vl);
        vint32mf2_t factor_i32 = __riscv_vreinterpret_v_u32mf2_i32mf2(factor_u32);

        vint64m1_t base64 = __riscv_vwadd_vx_i64m1(v32, 0, vl);
        vint64m1_t mul = __riscv_vwmul_vv_i64m1(v32, factor_i32, vl);

        vacc = __riscv_vadd_vv_i64m1_m(minclude, vacc, base64, vl);
        vint64m1_t diff = __riscv_vsub_vv_i64m1(mul, base64, vl);
        vacc = __riscv_vadd_vv_i64m1_m(mmul, vacc, diff, vl);

        i += (int)vl;
    }

    vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero64, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(red);
}
