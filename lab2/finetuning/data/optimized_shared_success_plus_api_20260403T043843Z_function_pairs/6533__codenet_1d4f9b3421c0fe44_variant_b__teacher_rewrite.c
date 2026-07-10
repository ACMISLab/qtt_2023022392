/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6533
 * Dataset record id: teacher::codenet_1d4f9b3421c0fe44_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1d4f9b3421c0fe44_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int composite_neighborhood_block_score(
    const int *matrix,
    int rows,
    int cols,
    int in_stride,
    int max_value,
    unsigned char *composite_flag,
    int *score,
    int out_stride
) {
    if (matrix == 0 || composite_flag == 0 || score == 0) return -1;
    if (rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols || max_value < 0) return -1;

    for (int i = 0; i <= max_value; ++i) {
        composite_flag[i] = 0;
    }
    composite_flag[0] = 1;
    if (max_value >= 1) {
        composite_flag[1] = 1;
    }

    for (int i = 2; i <= max_value; ++i) {
        if (composite_flag[i] == 0) {
            for (int j = 2; j <= max_value; ++j) {
                if (i > max_value / j) break;
                composite_flag[i * j] = 1;
            }
        }
    }

    int total_score = 0;
    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int acc = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) continue;
                        const int *row_ptr = matrix + nr * in_stride;

                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) continue;
                            int v = row_ptr[nc];
                            unsigned int mag = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                            if (mag <= (unsigned int)max_value) {
                                acc += (int)composite_flag[mag];
                            }
                        }
                    }

                    score[r * out_stride + c] = acc;
                    total_score += acc;
                }
            }
        }
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int composite_neighborhood_block_score(const int *matrix, int rows, int cols, int in_stride, int max_value, unsigned char *composite_flag, int *score, int out_stride)
{
    if (matrix == 0 || composite_flag == 0 || score == 0) return -1;
    if (rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols || max_value < 0) return -1;

    const int max_plus_one = max_value + 1;
    for (int i = 0; i < max_plus_one; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(max_plus_one - i));
        __riscv_vse8_v_u8m1((uint8_t *)(composite_flag + i), __riscv_vmv_v_x_u8m1(0, vl), vl);
        i += (int)vl;
    }
    composite_flag[0] = 1;
    if (max_value >= 1) composite_flag[1] = 1;

    for (int p = 2; (long long)p * (long long)p <= (long long)max_value; ++p) {
        if (composite_flag[p] == 0) {
            for (int m = p * p; m <= max_value; m += p) {
                composite_flag[m] = 1;
            }
        }
    }

    int total_scalar = 0;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int nr = r - 1; nr <= r + 1; ++nr) {
                    if (nr < 0 || nr >= rows) continue;
                    const int *row_ptr = matrix + nr * in_stride;
                    for (int nc = c - 1; nc <= c + 1; ++nc) {
                        if (nc < 0 || nc >= cols) continue;
                        int v = row_ptr[nc];
                        unsigned int mag = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                        if (mag <= (unsigned int)max_value) {
                            acc += (int)composite_flag[mag];
                        }
                    }
                }
                score[r * out_stride + c] = acc;
                total_scalar += acc;
            }
        }
        return total_scalar;
    }

    for (int r = 0; r < rows; r += (rows - 1)) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                if (nr < 0 || nr >= rows) continue;
                const int *row_ptr = matrix + nr * in_stride;
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if (nc < 0 || nc >= cols) continue;
                    int v = row_ptr[nc];
                    unsigned int mag = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    if (mag <= (unsigned int)max_value) {
                        acc += (int)composite_flag[mag];
                    }
                }
            }
            score[r * out_stride + c] = acc;
            total_scalar += acc;
        }
    }

    const int interior_cols = cols - 2;
    size_t vl = __riscv_vsetvl_e32m4((size_t)interior_cols);
    const vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
    vuint32m4_t v_total = __riscv_vmv_v_x_u32m4(0, vl);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row0 = matrix + (r - 1) * in_stride;
        const int *row1 = matrix + r * in_stride;
        const int *row2 = matrix + (r + 1) * in_stride;
        int *out = score + r * out_stride;

        for (int c = 0; c < cols; c += (cols - 1)) {
            int acc = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                const int *row_ptr = matrix + nr * in_stride;
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if (nc < 0 || nc >= cols) continue;
                    int v = row_ptr[nc];
                    unsigned int mag = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    if (mag <= (unsigned int)max_value) {
                        acc += (int)composite_flag[mag];
                    }
                }
            }
            out[c] = acc;
            total_scalar += acc;
        }

        const int full = (interior_cols / (int)vl) * (int)vl;
        for (int off = 0; off < full; off += (int)vl) {
            const int c = 1 + off;

            vuint8m1_t acc8 = vzero8;

            const vint32m4_t a0 = __riscv_vle32_v_i32m4((const int32_t *)(row0 + c - 1), vl);
            const vint32m4_t a1 = __riscv_vle32_v_i32m4((const int32_t *)(row0 + c), vl);
            const vint32m4_t a2 = __riscv_vle32_v_i32m4((const int32_t *)(row0 + c + 1), vl);
            const vint32m4_t b0 = __riscv_vle32_v_i32m4((const int32_t *)(row1 + c - 1), vl);
            const vint32m4_t b1 = __riscv_vle32_v_i32m4((const int32_t *)(row1 + c), vl);
            const vint32m4_t b2 = __riscv_vle32_v_i32m4((const int32_t *)(row1 + c + 1), vl);
            const vint32m4_t c0 = __riscv_vle32_v_i32m4((const int32_t *)(row2 + c - 1), vl);
            const vint32m4_t c1 = __riscv_vle32_v_i32m4((const int32_t *)(row2 + c), vl);
            const vint32m4_t c2 = __riscv_vle32_v_i32m4((const int32_t *)(row2 + c + 1), vl);

            {
                vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(a0, 0, vl);
                vuint32m4_t vidx = __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmerge_vvm_i32m4(a0, __riscv_vneg_v_i32m4(a0, vl), mneg, vl));
                vbool8_t min = __riscv_vmsleu_vx_u32m4_b8(vidx, (unsigned)max_value, vl);
                vuint8m1_t vload = __riscv_vloxei32_v_u8m1_m(min, (const uint8_t *)composite_flag, vidx, vl);
                acc8 = __riscv_vadd_vv_u8m1(acc8, __riscv_vmerge_vvm_u8m1(vzero8, vload, min, vl), vl);
            }
            {
                vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(a1, 0, vl);
                vuint32m4_t vidx = __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmerge_vvm_i32m4(a1, __riscv_vneg_v_i32m4(a1, vl), mneg, vl));
                vbool8_t min = __riscv_vmsleu_vx_u32m4_b8(vidx, (unsigned)max_value, vl);
                vuint8m1_t vload = __riscv_vloxei32_v_u8m1_m(min, (const uint8_t *)composite_flag, vidx, vl);
                acc8 = __riscv_vadd_vv_u8m1(acc8, __riscv_vmerge_vvm_u8m1(vzero8, vload, min, vl), vl);
            }
            {
                vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(a2, 0, vl);
                vuint32m4_t vidx = __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmerge_vvm_i32m4(a2, __riscv_vneg_v_i32m4(a2, vl), mneg, vl));
                vbool8_t min = __riscv_vmsleu_vx_u32m4_b8(vidx, (unsigned)max_value, vl);
                vuint8m1_t vload = __riscv_vloxei32_v_u8m1_m(min, (const uint8_t *)composite_flag, vidx, vl);
                acc8 = __riscv_vadd_vv_u8m1(acc8, __riscv_vmerge_vvm_u8m1(vzero8, vload, min, vl), vl);
            }
            {
                vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(b0, 0, vl);
                vuint32m4_t vidx = __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmerge_vvm_i32m4(b0, __riscv_vneg_v_i32m4(b0, vl), mneg, vl));
                vbool8_t min = __riscv_vmsleu_vx_u32m4_b8(vidx, (unsigned)max_value, vl);
                vuint8m1_t vload = __riscv_vloxei32_v_u8m1_m(min, (const uint8_t *)composite_flag, vidx, vl);
                acc8 = __riscv_vadd_vv_u8m1(acc8, __riscv_vmerge_vvm_u8m1(vzero8, vload, min, vl), vl);
            }
            {
                vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(b1, 0, vl);
                vuint32m4_t vidx = __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmerge_vvm_i32m4(b1, __riscv_vneg_v_i32m4(b1, vl), mneg, vl));
                vbool8_t min = __riscv_vmsleu_vx_u32m4_b8(vidx, (unsigned)max_value, vl);
                vuint8m1_t vload = __riscv_vloxei32_v_u8m1_m(min, (const uint8_t *)composite_flag, vidx, vl);
                acc8 = __riscv_vadd_vv_u8m1(acc8, __riscv_vmerge_vvm_u8m1(vzero8, vload, min, vl), vl);
            }
            {
                vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(b2, 0, vl);
                vuint32m4_t vidx = __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmerge_vvm_i32m4(b2, __riscv_vneg_v_i32m4(b2, vl), mneg, vl));
                vbool8_t min = __riscv_vmsleu_vx_u32m4_b8(vidx, (unsigned)max_value, vl);
                vuint8m1_t vload = __riscv_vloxei32_v_u8m1_m(min, (const uint8_t *)composite_flag, vidx, vl);
                acc8 = __riscv_vadd_vv_u8m1(acc8, __riscv_vmerge_vvm_u8m1(vzero8, vload, min, vl), vl);
            }
            {
                vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(c0, 0, vl);
                vuint32m4_t vidx = __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmerge_vvm_i32m4(c0, __riscv_vneg_v_i32m4(c0, vl), mneg, vl));
                vbool8_t min = __riscv_vmsleu_vx_u32m4_b8(vidx, (unsigned)max_value, vl);
                vuint8m1_t vload = __riscv_vloxei32_v_u8m1_m(min, (const uint8_t *)composite_flag, vidx, vl);
                acc8 = __riscv_vadd_vv_u8m1(acc8, __riscv_vmerge_vvm_u8m1(vzero8, vload, min, vl), vl);
            }
            {
                vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(c1, 0, vl);
                vuint32m4_t vidx = __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmerge_vvm_i32m4(c1, __riscv_vneg_v_i32m4(c1, vl), mneg, vl));
                vbool8_t min = __riscv_vmsleu_vx_u32m4_b8(vidx, (unsigned)max_value, vl);
                vuint8m1_t vload = __riscv_vloxei32_v_u8m1_m(min, (const uint8_t *)composite_flag, vidx, vl);
                acc8 = __riscv_vadd_vv_u8m1(acc8, __riscv_vmerge_vvm_u8m1(vzero8, vload, min, vl), vl);
            }
            {
                vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(c2, 0, vl);
                vuint32m4_t vidx = __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmerge_vvm_i32m4(c2, __riscv_vneg_v_i32m4(c2, vl), mneg, vl));
                vbool8_t min = __riscv_vmsleu_vx_u32m4_b8(vidx, (unsigned)max_value, vl);
                vuint8m1_t vload = __riscv_vloxei32_v_u8m1_m(min, (const uint8_t *)composite_flag, vidx, vl);
                acc8 = __riscv_vadd_vv_u8m1(acc8, __riscv_vmerge_vvm_u8m1(vzero8, vload, min, vl), vl);
            }

            const vuint32m4_t v_acc32 = __riscv_vzext_vf4_u32m4(acc8, vl);
            __riscv_vse32_v_i32m4((int32_t *)(out + c), __riscv_vreinterpret_v_u32m4_i32m4(v_acc32), vl);
            v_total = __riscv_vadd_vv_u32m4(v_total, v_acc32, vl);
        }

        for (int c = 1 + full; c < cols - 1; ++c) {
            int acc = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                const int *row_ptr = matrix + nr * in_stride;
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    int v = row_ptr[nc];
                    unsigned int mag = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    if (mag <= (unsigned int)max_value) {
                        acc += (int)composite_flag[mag];
                    }
                }
            }
            out[c] = acc;
            total_scalar += acc;
        }
    }

    const vuint32m1_t v_red = __riscv_vredsum_vs_u32m4_u32m1(v_total, __riscv_vmv_v_x_u32m1(0u, 1), vl);
    return total_scalar + (int)__riscv_vmv_x_s_u32m1_u32(v_red);
}
