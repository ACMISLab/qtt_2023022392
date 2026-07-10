/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3350
 * Dataset record id: teacher::codenet_7f9d00c380c9106d_variant_a::grounded_direct_v1
 * sample_id: codenet_7f9d00c380c9106d_variant_a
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
int count_stride_quad_sums(const int *arr, int len, int stride, int target, int *bin_counts, int bin_len) {
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    if (bin_counts != 0 && bin_len > 0) {
        for (int i = 0; i < bin_len; ++i) {
            bin_counts[i] = 0;
        }
    }

    int total = 0;
    for (int i = 0; i + 3 * stride < len; i += stride) {
        int ai = arr[i];
        for (int j = i + stride; j + 2 * stride < len; j += stride) {
            int aij = ai + arr[j];
            for (int k = j + stride; k + stride < len; k += stride) {
                int aijk = aij + arr[k];
                for (int m = k + stride; m < len; m += stride) {
                    int sum = aijk + arr[m];
                    if (sum == target) {
                        ++total;
                        if (bin_counts != 0 && bin_len > 0) {
                            int idx = (i / stride + j / stride + k / stride + m / stride) % bin_len;
                            bin_counts[idx] += 1;
                        }
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_quad_sums(const int *arr, int len, int stride, int target, int *bin_counts, int bin_len)
{
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    if (bin_counts != 0 && bin_len > 0) {
        for (int i = 0; i < bin_len; ++i) {
            bin_counts[i] = 0;
        }
    }

    int total = 0;
    int qmax = (len - 1) / stride;
    if (qmax < 3) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int bin_enabled = (bin_counts != 0 && bin_len > 0);

    for (int qi = 0; qi <= qmax - 3; ++qi) {
        int ai = arr[qi * stride];
        for (int qj = qi + 1; qj <= qmax - 2; ++qj) {
            int aij = ai + arr[qj * stride];
            for (int qk = qj + 1; qk <= qmax - 1; ++qk) {
                int aijk = aij + arr[qk * stride];
                int base_qm = qk + 1;
                int remaining = qmax - base_qm + 1;
                int done = 0;
                size_t vl_acc = 0;
                vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, 1);

                while (done < remaining) {
                    size_t request = (size_t)(remaining - done);
                    if (bin_enabled && (size_t)bin_len < request) {
                        request = (size_t)bin_len;
                    }
                    size_t vl = __riscv_vsetvl_e32m1(request);
                    if (vl_acc == 0) {
                        vl_acc = vl;
                        vcnt = __riscv_vmv_v_x_i32m1(0, vl_acc);
                    }
                    const int *m_ptr = arr + (base_qm + done) * stride;
                    vint32m1_t vm = __riscv_vlse32_v_i32m1(m_ptr, byte_stride, vl);
                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(vm, aijk, vl);
                    vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                    vcnt = __riscv_vadd_vx_i32m1_m(m_eq, vcnt, 1, vl);

                    if (bin_enabled) {
                        int idx0 = (qi + qj + qk + base_qm + done) % bin_len;
                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)idx0, vl);
                        vbool32_t m_wrap = __riscv_vmsgeu_vx_u32m1_b32(vidx, (uint32_t)bin_len, vl);
                        vuint32m1_t vidx_sub = __riscv_vsub_vx_u32m1(vidx, (uint32_t)bin_len, vl);
                        vuint32m1_t vidx_mod = __riscv_vmerge_vvm_u32m1(vidx, vidx_sub, m_wrap, vl);
                        vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx_mod, 2, vl);

                        vint32m1_t vbin = __riscv_vloxei32_v_i32m1(bin_counts, voff, vl);
                        vbin = __riscv_vadd_vx_i32m1_m(m_eq, vbin, 1, vl);
                        __riscv_vsoxei32_v_i32m1_m(m_eq, bin_counts, voff, vbin, vl);
                    }

                    done += (int)vl;
                }

                (void)__riscv_vsetvl_e32m1(vl_acc);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl_acc);
                int tmp = 0;
                __riscv_vse32_v_i32m1(&tmp, vred, 1);
                total += tmp;
            }
        }
    }

    return total;
}
