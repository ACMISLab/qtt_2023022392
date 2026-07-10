/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4219
 * Dataset record id: teacher::codenet_a1c83042afc74968_variant_b::grounded_direct_v1
 * sample_id: codenet_a1c83042afc74968_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void accumulate_multiples_neighborhood(int rows, int cols, const float src[rows][cols], float dst[rows][cols]) {
    int r, c, mr, mc, dr, dc;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            dst[r][c] = 0.0f;
        }
    }

    for (r = 1; r < rows; ++r) {
        for (c = 1; c < cols; ++c) {
            float base = src[r][c];
            if (base == 0.0f) {
                continue;
            }

            for (mr = 1; mr * r < rows; ++mr) {
                int rr = mr * r;
                for (mc = 1; mc * c < cols; ++mc) {
                    int cc = mc * c;

                    for (dr = -1; dr <= 1; ++dr) {
                        int nr = rr + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }

                        for (dc = -1; dc <= 1; ++dc) {
                            int nc = cc + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }

                            int adr = (dr < 0) ? -dr : dr;
                            int adc = (dc < 0) ? -dc : dc;
                            int dist = adr + adc;
                            dst[nr][nc] += base / (float)(mr + mc + dist);
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_multiples_neighborhood(int rows, int cols, const float src[rows][cols], float dst[rows][cols]) {
    int r, c, mr, mc, dr, dc;
    const size_t vl3 = 3;
    const vuint32m1_t vid3 = __riscv_vid_v_u32m1(vl3);
    const vbool32_t m_center = __riscv_vmseq_vx_u32m1_b32(vid3, 1, vl3);

    for (r = 0; r < rows; ++r) {
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(&dst[r][j], vz, vl);
            j += (int)vl;
        }
    }

    for (r = 1; r < rows; ++r) {
        for (c = 1; c < cols; ++c) {
            float base = src[r][c];
            if (base == 0.0f) {
                continue;
            }

            for (mr = 1; mr * r < rows; ++mr) {
                int rr = mr * r;
                for (mc = 1; mc * c < cols; ++mc) {
                    int cc = mc * c;

                    for (dr = -1; dr <= 1; ++dr) {
                        int nr = rr + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }

                        int adr = (dr < 0) ? -dr : dr;

                        if (cc > 0 && cc + 1 < cols) {
                            float *p = &dst[nr][cc - 1];
                            float outer_add = base / (float)(mr + mc + adr + 1);
                            float center_add = base / (float)(mr + mc + adr);

                            vfloat32m1_t v = __riscv_vle32_v_f32m1(p, vl3);
                            vfloat32m1_t vouter = __riscv_vfmv_v_f_f32m1(outer_add, vl3);
                            vfloat32m1_t vcenter = __riscv_vfmv_v_f_f32m1(center_add, vl3);
                            vfloat32m1_t vadd = __riscv_vmerge_vvm_f32m1(vouter, vcenter, m_center, vl3);
                            v = __riscv_vfadd_vv_f32m1(v, vadd, vl3);
                            __riscv_vse32_v_f32m1(p, v, vl3);
                        } else {
                            for (dc = -1; dc <= 1; ++dc) {
                                int nc = cc + dc;
                                if (nc < 0 || nc >= cols) {
                                    continue;
                                }

                                int adc = (dc < 0) ? -dc : dc;
                                int dist = adr + adc;
                                dst[nr][nc] += base / (float)(mr + mc + dist);
                            }
                        }
                    }
                }
            }
        }
    }
}
