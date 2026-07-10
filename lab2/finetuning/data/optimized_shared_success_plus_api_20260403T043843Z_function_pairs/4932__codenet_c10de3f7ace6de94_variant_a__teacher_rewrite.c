/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4932
 * Dataset record id: teacher::codenet_c10de3f7ace6de94_variant_a::grounded_direct_v1
 * sample_id: codenet_c10de3f7ace6de94_variant_a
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
int count_strided_match_windows(const int *x, int n, int stride, int target, int *window_count)
{
    if (x == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total_hits = 0;
    int windows = (n + stride - 1) / stride;

    for (int w = 0; w < windows; ++w) {
        int base = w * stride;
        int local_hits = 0;

        for (int ii = 0; ii < stride && base + ii < n; ++ii) {
            int a = x[base + ii];
            for (int jj = 1; jj <= 4 && base + ii + jj * stride < n; ++jj) {
                const int *p = x + base + ii + jj * stride;
                for (int kk = 0; kk < 3 && base + ii + jj * stride + kk < n; ++kk) {
                    if (a + p[kk] + ii + jj + kk == target) {
                        ++local_hits;
                        ++total_hits;
                        break;
                    }
                }
            }
        }

        if (window_count != 0) {
            window_count[w] = local_hits;
        }
    }

    return total_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_match_windows(const int *x, int n, int stride, int target, int *window_count)
{
    if (x == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total_hits = 0;
    int windows = (n + stride - 1) / stride;

    for (int w = 0; w < windows; ++w) {
        int base = w * stride;
        int len = n - base;
        if (len > stride) {
            len = stride;
        }

        int local_hits = 0;
        if (len > 0) {
            size_t remaining = (size_t)len;
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            size_t vlmax = vl;

            vint32m1_t hits_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

            int i = 0;
            while (remaining > 0) {
                vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t va = __riscv_vle32_v_i32m1(x + base + i, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vii_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
                vint32m1_t vii = __riscv_vreinterpret_v_u32m1_i32m1(vii_u);

                for (int jj = 1; jj <= 4; ++jj) {
                    int base_j = base + i + jj * stride;
                    if (base_j >= n) {
                        continue;
                    }

                    vbool32_t hit = __riscv_vmclr_m_b32(vl);

                    for (int kk = 0; kk < 3; ++kk) {
                        int base_k = base_j + kk;
                        if (base_k >= n) {
                            break;
                        }

                        int valid_k_int = n - base_k;
                        if (valid_k_int > (int)vl) {
                            valid_k_int = (int)vl;
                        }
                        if (valid_k_int <= 0) {
                            break;
                        }

                        size_t vlk = (size_t)valid_k_int;
                        vint32m1_t vp = __riscv_vle32_v_i32m1(x + base_k, vlk);

                        vint32m1_t vtmp = __riscv_vadd_vv_i32m1(va, vp, vlk);
                        vtmp = __riscv_vadd_vv_i32m1(vtmp, vii, vlk);
                        vtmp = __riscv_vadd_vx_i32m1(vtmp, jj + kk, vlk);

                        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vtmp, target, vlk);
                        vbool32_t not_hit = __riscv_vmnot_m_b32(hit, vlk);
                        vbool32_t new_m = __riscv_vmand_mm_b32(m, not_hit, vlk);

                        hit = __riscv_vmor_mm_b32(hit, m, vlk);
                        hits_acc = __riscv_vadd_vx_i32m1_m(new_m, hits_acc, 1, vlk);
                    }
                }

                i += (int)vl;
                remaining -= vl;
            }

            vint32m1_t red =
                __riscv_vredsum_vs_i32m1_i32m1(hits_acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
            local_hits = __riscv_vmv_x_s_i32m1_i32(red);
            total_hits += local_hits;
        }

        if (window_count != 0) {
            window_count[w] = local_hits;
        }
    }

    return total_hits;
}
