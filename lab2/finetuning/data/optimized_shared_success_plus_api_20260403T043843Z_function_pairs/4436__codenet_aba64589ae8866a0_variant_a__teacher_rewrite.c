/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4436
 * Dataset record id: teacher::codenet_aba64589ae8866a0_variant_a::grounded_direct_v1
 * sample_id: codenet_aba64589ae8866a0_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int refine_strided_series(const int *input, int n, int stride, int rounds, int limit, int *buffer_a, int *buffer_b) {
    if (input == 0 || buffer_a == 0 || buffer_b == 0 || n <= 0 || stride <= 0 || rounds < 0 || limit < 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        buffer_a[i] = input[i * stride];
    }

    int *curr = buffer_a;
    int *next = buffer_b;
    long long checksum = 0;

    for (int r = 0; r < rounds; ++r) {
        if (n == 1) {
            next[0] = curr[0];
            checksum += (next[0] >= 0) ? next[0] : -(long long)next[0];
        } else {
            next[0] = curr[0];
            next[n - 1] = curr[n - 1];
            checksum += (next[0] >= 0) ? next[0] : -(long long)next[0];
            checksum += (next[n - 1] >= 0) ? next[n - 1] : -(long long)next[n - 1];

            for (int i = 1; i < n - 1; ++i) {
                const int *p = curr + i;
                int mixed = p[-1] + p[1] - p[0];

                if (((i + r) & 1) && p[0] < 0) {
                    mixed -= p[0] / 2;
                } else if (!((i + r) & 1) && p[0] > 0) {
                    mixed += p[0] / 3;
                }

                if (mixed > limit) {
                    next[i] = limit;
                } else if (mixed < -limit) {
                    next[i] = -limit;
                } else {
                    next[i] = mixed;
                }

                checksum += (next[i] >= 0) ? next[i] : -(long long)next[i];
            }
        }

        int *tmp = curr;
        curr = next;
        next = tmp;
    }

    if (curr != buffer_a) {
        for (int i = 0; i < n; ++i) {
            buffer_a[i] = curr[i];
        }
    }

    return (int)(checksum & 0x7fffffffLL);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_strided_series(const int *input, int n, int stride, int rounds, int limit, int *buffer_a, int *buffer_b)
{
    if (input == 0 || buffer_a == 0 || buffer_b == 0 || n <= 0 || stride <= 0 || rounds < 0 || limit < 0) {
        return -1;
    }

    const size_t vlmax_e32 = __riscv_vsetvlmax_e32m1();

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vin = __riscv_vlse32_v_i32m1(input + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        __riscv_vse32_v_i32m1(buffer_a + i, vin, vl);
        i += (int)vl;
    }

    int *curr = buffer_a;
    int *next = buffer_b;
    long long checksum = 0;

    const int div3_magic = 0x55555556;

    for (int r = 0; r < rounds; ++r) {
        if (n == 1) {
            next[0] = curr[0];
            checksum += (next[0] >= 0) ? next[0] : -(long long)next[0];
        } else {
            next[0] = curr[0];
            next[n - 1] = curr[n - 1];
            checksum += (next[0] >= 0) ? next[0] : -(long long)next[0];
            checksum += (next[n - 1] >= 0) ? next[n - 1] : -(long long)next[n - 1];

            const int neg_limit = -limit;
            const size_t span = (size_t)(n - 2);
            size_t offset = 0;
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax_e32);

            while (offset < span) {
                size_t vl = __riscv_vsetvl_e32m1(span - offset);
                int idx = 1 + (int)offset;

                vint32m1_t vleft = __riscv_vle32_v_i32m1(curr + idx - 1, vl);
                vint32m1_t vcenter = __riscv_vle32_v_i32m1(curr + idx, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(curr + idx + 1, vl);
                vint32m1_t vmixed = __riscv_vsub_vv_i32m1(__riscv_vadd_vv_i32m1(vleft, vright, vl), vcenter, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (unsigned)(idx + r), vl);
                vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(vindex, 1u, vl), 0u, vl);
                vbool32_t meven = __riscv_vmnot_m_b32(modd, vl);

                vbool32_t mcneg = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vl);
                vbool32_t mcpos = __riscv_vmsgt_vx_i32m1_b32(vcenter, 0, vl);

                vbool32_t mcond_a = __riscv_vmand_mm_b32(modd, mcneg, vl);
                vbool32_t mcond_b = __riscv_vmand_mm_b32(meven, mcpos, vl);

                vint32m1_t c_shr1 = __riscv_vsra_vx_i32m1(vcenter, 1, vl);
                vbool32_t mcodd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vcenter, 1, vl), 0, vl);
                vbool32_t madj = __riscv_vmand_mm_b32(mcneg, mcodd, vl);
                vint32m1_t c_div2 = __riscv_vadd_vx_i32m1_m(madj, c_shr1, 1, vl);

                vint32m1_t c_div3 = __riscv_vmulh_vx_i32m1(vcenter, div3_magic, vl);

                vmixed = __riscv_vsub_vv_i32m1_m(mcond_a, vmixed, c_div2, vl);
                vmixed = __riscv_vadd_vv_i32m1_m(mcond_b, vmixed, c_div3, vl);

                vmixed = __riscv_vmin_vx_i32m1(vmixed, limit, vl);
                vmixed = __riscv_vmax_vx_i32m1(vmixed, neg_limit, vl);

                __riscv_vse32_v_i32m1(next + idx, vmixed, vl);

                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vmixed, 0, vl);
                vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vmixed, vl);
                vint64m2_t vabs64 = __riscv_vneg_v_i64m2_m(mneg, v64, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, vabs64, vl);

                offset += vl;
            }

            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax_e32);
            checksum += (long long)__riscv_vmv_x_s_i64m1_i64(red);
        }

        int *tmp = curr;
        curr = next;
        next = tmp;
    }

    if (curr != buffer_a) {
        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(curr + i, vl);
            __riscv_vse32_v_i32m1(buffer_a + i, v, vl);
            i += (int)vl;
        }
    }

    return (int)(checksum & 0x7fffffffLL);
}
