/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1945
 * Dataset record id: teacher::codenet_45f8fb32431bcc4b_variant_b::grounded_direct_v1
 * sample_id: codenet_45f8fb32431bcc4b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int redirect_label_neighborhood_mean(int rows, int cols,
                                     int labels[rows][cols],
                                     int src_label,
                                     int dest_label,
                                     const float input[rows][cols],
                                     float output[rows][cols]) {
    int redirected = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *label_row = labels[r];
        for (int c = 0; c < cols; ++c) {
            if (label_row[c] == src_label) {
                label_row[c] = dest_label;
                ++redirected;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (labels[r][c] != dest_label) {
                output[r][c] = input[r][c];
                continue;
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            float sum = 0.0f;
            int count = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                const float *in_row = input[rr];
                const int *label_row = labels[rr];
                for (int cc = c0; cc <= c1; ++cc) {
                    if (label_row[cc] == dest_label) {
                        sum += in_row[cc];
                        ++count;
                    }
                }
            }

            output[r][c] = (count > 0) ? (sum / (float)count) : input[r][c];
        }
    }

    return redirected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int redirect_label_neighborhood_mean(int rows, int cols, int labels[rows][cols], int src_label, int dest_label, const float input[rows][cols], float output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vcnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        int *label_row = labels[r];
        for (int c = 0; c < cols; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const vint32m1_t vlab = __riscv_vle32_v_i32m1((const int32_t *)(label_row + c), vl);
            const vbool32_t m_src = __riscv_vmseq_vx_i32m1_b32(vlab, src_label, vl);

            vcnt_acc = __riscv_vadd_vx_i32m1_m(m_src, vcnt_acc, 1, vl);

            const vint32m1_t vnew = __riscv_vmerge_vxm_i32m1(vlab, dest_label, m_src, vl);
            __riscv_vse32_v_i32m1((int32_t *)(label_row + c), vnew, vl);

            c += (int)vl;
        }
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, vzero, vlmax);
    const int redirected = __riscv_vmv_x_s_i32m1_i32(vred);

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (labels[r][c] != dest_label) {
                    output[r][c] = input[r][c];
                    continue;
                }

                const int r0 = (r > 0) ? (r - 1) : r;
                const int r1 = (r + 1 < rows) ? (r + 1) : r;
                const int c0 = (c > 0) ? (c - 1) : c;
                const int c1 = (c + 1 < cols) ? (c + 1) : c;

                float sum = 0.0f;
                int count = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        if (labels[rr][cc] == dest_label) {
                            sum += input[rr][cc];
                            ++count;
                        }
                    }
                }
                output[r][c] = (count > 0) ? (sum / (float)count) : input[r][c];
            }
        }
        return redirected;
    }

    {
        const int r = 0;
        for (int c = 0; c < cols; ++c) {
            if (labels[r][c] != dest_label) {
                output[r][c] = input[r][c];
                continue;
            }

            const int r0 = 0;
            const int r1 = 1;
            const int c0 = (c > 0) ? (c - 1) : c;
            const int c1 = (c + 1 < cols) ? (c + 1) : c;

            float sum = 0.0f;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    if (labels[rr][cc] == dest_label) {
                        sum += input[rr][cc];
                        ++count;
                    }
                }
            }
            output[r][c] = (count > 0) ? (sum / (float)count) : input[r][c];
        }
    }

    for (int r = 1; r + 1 < rows; ++r) {
        {
            const int c = 0;
            if (labels[r][c] != dest_label) {
                output[r][c] = input[r][c];
            } else {
                const int r0 = r - 1;
                const int r1 = r + 1;
                const int c0 = 0;
                const int c1 = (cols > 1) ? 1 : 0;

                float sum = 0.0f;
                int count = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        if (labels[rr][cc] == dest_label) {
                            sum += input[rr][cc];
                            ++count;
                        }
                    }
                }
                output[r][c] = (count > 0) ? (sum / (float)count) : input[r][c];
            }
        }

        const int *lab_up = labels[r - 1];
        const int *lab_mid = labels[r];
        const int *lab_dn = labels[r + 1];
        const float *in_up = input[r - 1];
        const float *in_mid = input[r];
        const float *in_dn = input[r + 1];
        float *out_row = output[r];

        int c = 1;
        while (c < cols - 1) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const vint32m1_t vlab = __riscv_vle32_v_i32m1((const int32_t *)(lab_mid + c), vl);
            const vbool32_t m_dest = __riscv_vmseq_vx_i32m1_b32(vlab, dest_label, vl);

            const vfloat32m1_t vin = __riscv_vle32_v_f32m1((const float *)(in_mid + c), vl);

            vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t ll = __riscv_vle32_v_i32m1((const int32_t *)(lab_up + c - 1), vl);
            vbool32_t ml = __riscv_vmseq_vx_i32m1_b32(ll, dest_label, vl);
            vfloat32m1_t fl = __riscv_vle32_v_f32m1((const float *)(in_up + c - 1), vl);
            vsum = __riscv_vfadd_vv_f32m1_m(ml, vsum, fl, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(ml, vcnt, 1, vl);

            ll = __riscv_vle32_v_i32m1((const int32_t *)(lab_up + c), vl);
            ml = __riscv_vmseq_vx_i32m1_b32(ll, dest_label, vl);
            fl = __riscv_vle32_v_f32m1((const float *)(in_up + c), vl);
            vsum = __riscv_vfadd_vv_f32m1_m(ml, vsum, fl, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(ml, vcnt, 1, vl);

            ll = __riscv_vle32_v_i32m1((const int32_t *)(lab_up + c + 1), vl);
            ml = __riscv_vmseq_vx_i32m1_b32(ll, dest_label, vl);
            fl = __riscv_vle32_v_f32m1((const float *)(in_up + c + 1), vl);
            vsum = __riscv_vfadd_vv_f32m1_m(ml, vsum, fl, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(ml, vcnt, 1, vl);

            ll = __riscv_vle32_v_i32m1((const int32_t *)(lab_mid + c - 1), vl);
            ml = __riscv_vmseq_vx_i32m1_b32(ll, dest_label, vl);
            fl = __riscv_vle32_v_f32m1((const float *)(in_mid + c - 1), vl);
            vsum = __riscv_vfadd_vv_f32m1_m(ml, vsum, fl, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(ml, vcnt, 1, vl);

            ll = __riscv_vle32_v_i32m1((const int32_t *)(lab_mid + c), vl);
            ml = __riscv_vmseq_vx_i32m1_b32(ll, dest_label, vl);
            fl = __riscv_vle32_v_f32m1((const float *)(in_mid + c), vl);
            vsum = __riscv_vfadd_vv_f32m1_m(ml, vsum, fl, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(ml, vcnt, 1, vl);

            ll = __riscv_vle32_v_i32m1((const int32_t *)(lab_mid + c + 1), vl);
            ml = __riscv_vmseq_vx_i32m1_b32(ll, dest_label, vl);
            fl = __riscv_vle32_v_f32m1((const float *)(in_mid + c + 1), vl);
            vsum = __riscv_vfadd_vv_f32m1_m(ml, vsum, fl, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(ml, vcnt, 1, vl);

            ll = __riscv_vle32_v_i32m1((const int32_t *)(lab_dn + c - 1), vl);
            ml = __riscv_vmseq_vx_i32m1_b32(ll, dest_label, vl);
            fl = __riscv_vle32_v_f32m1((const float *)(in_dn + c - 1), vl);
            vsum = __riscv_vfadd_vv_f32m1_m(ml, vsum, fl, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(ml, vcnt, 1, vl);

            ll = __riscv_vle32_v_i32m1((const int32_t *)(lab_dn + c), vl);
            ml = __riscv_vmseq_vx_i32m1_b32(ll, dest_label, vl);
            fl = __riscv_vle32_v_f32m1((const float *)(in_dn + c), vl);
            vsum = __riscv_vfadd_vv_f32m1_m(ml, vsum, fl, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(ml, vcnt, 1, vl);

            ll = __riscv_vle32_v_i32m1((const int32_t *)(lab_dn + c + 1), vl);
            ml = __riscv_vmseq_vx_i32m1_b32(ll, dest_label, vl);
            fl = __riscv_vle32_v_f32m1((const float *)(in_dn + c + 1), vl);
            vsum = __riscv_vfadd_vv_f32m1_m(ml, vsum, fl, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(ml, vcnt, 1, vl);

            vfloat32m1_t mean = vsum;
            vbool32_t mk = __riscv_vmseq_vx_i32m1_b32(vcnt, 2, vl);
            mean = __riscv_vmerge_vvm_f32m1(mean, __riscv_vfdiv_vf_f32m1(vsum, 2.0f, vl), mk, vl);
            mk = __riscv_vmseq_vx_i32m1_b32(vcnt, 3, vl);
            mean = __riscv_vmerge_vvm_f32m1(mean, __riscv_vfdiv_vf_f32m1(vsum, 3.0f, vl), mk, vl);
            mk = __riscv_vmseq_vx_i32m1_b32(vcnt, 4, vl);
            mean = __riscv_vmerge_vvm_f32m1(mean, __riscv_vfdiv_vf_f32m1(vsum, 4.0f, vl), mk, vl);
            mk = __riscv_vmseq_vx_i32m1_b32(vcnt, 5, vl);
            mean = __riscv_vmerge_vvm_f32m1(mean, __riscv_vfdiv_vf_f32m1(vsum, 5.0f, vl), mk, vl);
            mk = __riscv_vmseq_vx_i32m1_b32(vcnt, 6, vl);
            mean = __riscv_vmerge_vvm_f32m1(mean, __riscv_vfdiv_vf_f32m1(vsum, 6.0f, vl), mk, vl);
            mk = __riscv_vmseq_vx_i32m1_b32(vcnt, 7, vl);
            mean = __riscv_vmerge_vvm_f32m1(mean, __riscv_vfdiv_vf_f32m1(vsum, 7.0f, vl), mk, vl);
            mk = __riscv_vmseq_vx_i32m1_b32(vcnt, 8, vl);
            mean = __riscv_vmerge_vvm_f32m1(mean, __riscv_vfdiv_vf_f32m1(vsum, 8.0f, vl), mk, vl);
            mk = __riscv_vmseq_vx_i32m1_b32(vcnt, 9, vl);
            mean = __riscv_vmerge_vvm_f32m1(mean, __riscv_vfdiv_vf_f32m1(vsum, 9.0f, vl), mk, vl);

            const vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vin, mean, m_dest, vl);
            __riscv_vse32_v_f32m1((float *)(out_row + c), vout, vl);

            c += (int)vl;
        }

        {
            const int c = cols - 1;
            if (labels[r][c] != dest_label) {
                output[r][c] = input[r][c];
            } else {
                const int r0 = r - 1;
                const int r1 = r + 1;
                const int c0 = (cols > 1) ? (cols - 2) : (cols - 1);
                const int c1 = cols - 1;

                float sum = 0.0f;
                int count = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        if (labels[rr][cc] == dest_label) {
                            sum += input[rr][cc];
                            ++count;
                        }
                    }
                }
                output[r][c] = (count > 0) ? (sum / (float)count) : input[r][c];
            }
        }
    }

    {
        const int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            if (labels[r][c] != dest_label) {
                output[r][c] = input[r][c];
                continue;
            }

            const int r0 = rows - 2;
            const int r1 = rows - 1;
            const int c0 = (c > 0) ? (c - 1) : c;
            const int c1 = (c + 1 < cols) ? (c + 1) : c;

            float sum = 0.0f;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    if (labels[rr][cc] == dest_label) {
                        sum += input[rr][cc];
                        ++count;
                    }
                }
            }
            output[r][c] = (count > 0) ? (sum / (float)count) : input[r][c];
        }
    }

    return redirected;
}
