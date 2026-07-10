/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0083
 * Dataset record id: seed_094_codenet_snippet_6789808a4d2fedc0
 * sample_id: seed_094_codenet_snippet_6789808a4d2fedc0
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
unsigned long long seed_fn_094_codenet_snip(const _Float16 *restrict cxs, int N, unsigned long long X) {
    unsigned long long ans = ~0ULL;

    for (int k = 1; k <= N; k++) {
        unsigned long long cAns = X * (unsigned long long)k;
        int rounds = (N + k - 1) / k;

        for (int i = 0; i < rounds; i++) {
            int b = N - k * i - 1;
            if (b < 0) {
                break;
            }

            float vb = (float)cxs[b];
            float vm = 0.0f;
            if (b - k >= 0) {
                vm = (float)cxs[b - k];
            }

            float clenf = (b - k >= 0) ? (vb - vm) : vb;
            if (clenf < 0.0f) {
                clenf = 0.0f;
            }
            unsigned long long clen = (unsigned long long)clenf;

            if (i == 0) {
                cAns += clen * 5ULL;
            } else {
                cAns += clen * (unsigned long long)(2 * (i + 1) + 1);
            }
        }

        if (cAns < ans) {
            ans = cAns;
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long seed_fn_094_codenet_snip(const _Float16 *restrict cxs, int N, unsigned long long X) {
    unsigned long long ans = ~0ULL;

    for (int k = 1; k <= N; k++) {
        unsigned long long cAns = X * (unsigned long long)k;
        int rounds = (N + k - 1) / k;

        if (rounds > 0) {
            int b0 = N - 1;
            float vb0 = (float)cxs[b0];
            float vm0 = 0.0f;
            if (b0 - k >= 0) {
                vm0 = (float)cxs[b0 - k];
            }
            float clenf0 = vb0 - vm0;
            if (clenf0 < 0.0f) {
                clenf0 = 0.0f;
            }
            cAns += (unsigned long long)clenf0 * 5ULL;

            if (rounds > 1) {
                int last_i = rounds - 1;

                if (last_i > 1) {
                    ptrdiff_t stride_bytes = -(ptrdiff_t)k * (ptrdiff_t)sizeof(_Float16);
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(last_i - 1));
                    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0, vlmax);

                    int i = 1;
                    while (i < last_i) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(last_i - i));
                        int b = N - k * i - 1;
                        const _Float16 *pb = cxs + b;
                        const _Float16 *pm = pb - k;

                        vfloat16mf2_t vb_h = __riscv_vlse16_v_f16mf2(pb, stride_bytes, vl);
                        vfloat16mf2_t vm_h = __riscv_vlse16_v_f16mf2(pm, stride_bytes, vl);
                        vfloat32m1_t vb = __riscv_vfwcvt_f_f_v_f32m1(vb_h, vl);
                        vfloat32m1_t vm = __riscv_vfwcvt_f_f_v_f32m1(vm_h, vl);

                        vfloat32m1_t diff = __riscv_vfsub_vv_f32m1(vb, vm, vl);
                        vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                        vfloat32m1_t diffp = __riscv_vfmax_vv_f32m1(diff, z, vl);
                        vuint64m2_t clen = __riscv_vfwcvt_xu_f_v_u64m2(diffp, vl);

                        vuint64m2_t vid = __riscv_vid_v_u64m2(vl);
                        vuint64m2_t idx = __riscv_vadd_vx_u64m2(vid, (uint64_t)i, vl);
                        vuint64m2_t weight = __riscv_vadd_vx_u64m2(__riscv_vmul_vx_u64m2(idx, 2ULL, vl), 3ULL, vl);
                        vuint64m2_t term = __riscv_vmul_vv_u64m2(clen, weight, vl);
                        vacc = __riscv_vadd_vv_u64m2(vacc, term, vl);

                        i += (int)vl;
                    }

                    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, 1);
                    vuint64m1_t vsum = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero, vlmax);
                    cAns += (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vsum);
                }

                int blast = N - k * last_i - 1;
                float vblast = (float)cxs[blast];
                float clenfl = vblast;
                if (clenfl < 0.0f) {
                    clenfl = 0.0f;
                }
                unsigned long long clenl = (unsigned long long)clenfl;
                cAns += clenl * (unsigned long long)(2 * last_i + 3);
            }
        }

        if (cAns < ans) {
            ans = cAns;
        }
    }

    return ans;
}
