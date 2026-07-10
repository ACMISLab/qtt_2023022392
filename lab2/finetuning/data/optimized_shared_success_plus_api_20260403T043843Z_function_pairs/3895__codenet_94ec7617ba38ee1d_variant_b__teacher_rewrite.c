/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3895
 * Dataset record id: teacher::codenet_94ec7617ba38ee1d_variant_b::grounded_direct_v1
 * sample_id: codenet_94ec7617ba38ee1d_variant_b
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
int periodic_block_neighbor_blend(const int *src, int *dst, int rows, int cols, int step_r, int step_c) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (step_r <= 0) {
        step_r = 1;
    }
    if (step_c <= 0) {
        step_c = 1;
    }

    int base_r = step_r;
    int base_c = step_c;
    int walk_r = base_r;
    int walk_c = base_c;
    long long budget = (long long)rows * (long long)cols + base_r + base_c;

    while (walk_r != walk_c && budget > 0) {
        while (walk_r > walk_c && budget > 0) {
            walk_c += base_c;
            budget--;
        }
        if (walk_r == walk_c || budget <= 0) {
            break;
        }
        walk_r += base_r;
        budget--;
    }

    int period = (walk_r == walk_c) ? walk_r : (base_r + base_c);
    if (period <= 0) {
        period = 1;
    }

    int block_row = 0;
    while (block_row < rows) {
        int row_end = block_row + base_r;
        if (row_end > rows) {
            row_end = rows;
        }

        int block_col = 0;
        while (block_col < cols) {
            int col_end = block_col + base_c;
            if (col_end > cols) {
                col_end = cols;
            }

            long long block_sum = 0;
            int block_count = 0;
            int r = block_row;

            while (r < row_end) {
                int base = r * cols;
                int c = block_col;
                while (c < col_end) {
                    block_sum += src[base + c];
                    block_count++;
                    c++;
                }
                r++;
            }

            int block_avg = block_count > 0 ? (int)(block_sum / block_count) : 0;

            r = block_row;
            while (r < row_end) {
                int c = block_col;
                while (c < col_end) {
                    long long neighbor_sum = 0;
                    int neighbor_count = 0;
                    int nr = r - 1;

                    while (nr <= r + 1) {
                        int nc = c - 1;
                        while (nc <= c + 1) {
                            if (nr >= block_row && nr < row_end && nc >= block_col && nc < col_end) {
                                neighbor_sum += src[nr * cols + nc];
                                neighbor_count++;
                            }
                            nc++;
                        }
                        nr++;
                    }

                    int idx = r * cols + c;
                    int neighbor_avg = neighbor_count > 0 ? (int)(neighbor_sum / neighbor_count) : src[idx];

                    if ((((r - block_row) + (c - block_col)) % period) == 0) {
                        dst[idx] = block_avg;
                    } else {
                        dst[idx] = (src[idx] + neighbor_avg) / 2;
                    }
                    c++;
                }
                r++;
            }

            block_col = col_end;
        }

        block_row = row_end;
    }

    return period;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int periodic_block_neighbor_blend(const int *src, int *dst, int rows, int cols, int step_r, int step_c)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (step_r <= 0) {
        step_r = 1;
    }
    if (step_c <= 0) {
        step_c = 1;
    }

    int base_r = step_r;
    int base_c = step_c;
    int walk_r = base_r;
    int walk_c = base_c;
    long long budget = (long long)rows * (long long)cols + base_r + base_c;

    while (walk_r != walk_c && budget > 0) {
        while (walk_r > walk_c && budget > 0) {
            walk_c += base_c;
            budget--;
        }
        if (walk_r == walk_c || budget <= 0) {
            break;
        }
        walk_r += base_r;
        budget--;
    }

    int period = (walk_r == walk_c) ? walk_r : (base_r + base_c);
    if (period <= 0) {
        period = 1;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
    const vint64m1_t vzero64m1 = __riscv_vmv_v_x_i64m1(0, 1);

    int block_row = 0;
    while (block_row < rows) {
        int row_end = block_row + base_r;
        if (row_end > rows) {
            row_end = rows;
        }

        int block_col = 0;
        while (block_col < cols) {
            int col_end = block_col + base_c;
            if (col_end > cols) {
                col_end = cols;
            }

            const int block_h = row_end - block_row;
            const int block_w = col_end - block_col;
            const int block_count = block_h * block_w;

            vint64m2_t vacc = vzero64;
            for (int r = block_row; r < row_end; ++r) {
                const int32_t *row_ptr = (const int32_t *)(src + (size_t)r * (size_t)cols + (size_t)block_col);
                for (int c = 0; c < block_w; c += (int)vlmax) {
                    const int rem = block_w - c;
                    const size_t chunk = (rem < (int)vlmax) ? (size_t)rem : vlmax;
                    const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);

                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m, row_ptr + c, vlmax);
                    v = __riscv_vmerge_vvm_i32m1(vzero32, v, m, vlmax);
                    const vint64m2_t vw = __riscv_vwadd_vx_i64m2(v, 0, vlmax);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vw, vlmax);
                }
            }

            const vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64m1, vlmax);
            const long long block_sum = (long long)__riscv_vmv_x_s_i64m1_i64(red);
            const int block_avg = (block_count > 0) ? (int)(block_sum / (long long)block_count) : 0;

            for (int r = block_row; r < row_end; ++r) {
                const int off_r = r - block_row;
                const int has_up = (r > block_row);
                const int has_dn = (r + 1 < row_end);
                const int row_count = 1 + has_up + has_dn;

                const int32_t *row_cur = (const int32_t *)(src + (size_t)r * (size_t)cols);
                const int32_t *row_up = has_up ? (const int32_t *)(src + (size_t)(r - 1) * (size_t)cols) : 0;
                const int32_t *row_dn = has_dn ? (const int32_t *)(src + (size_t)(r + 1) * (size_t)cols) : 0;

                for (int c = block_col; c < col_end; ) {
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)(col_end - c));
                    const vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
                    const vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);

                    const vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid_u, (uint32_t)c, vl);
                    const vbool32_t mleft = __riscv_vmsgtu_vx_u32m1_b32(vcol, (uint32_t)block_col, vl);
                    const vbool32_t mright = __riscv_vmsltu_vx_u32m1_b32(vcol, (uint32_t)(col_end - 1), vl);

                    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

                    const vint32m1_t vleft1 = __riscv_vmerge_vvm_i32m1(vzero, vone, mleft, vl);
                    const vint32m1_t vright1 = __riscv_vmerge_vvm_i32m1(vzero, vone, mright, vl);
                    const vint32m1_t vcol_count =
                        __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vleft1, vright1, vl), vone, vl);
                    const vint32m1_t vcnt32 = __riscv_vmul_vx_i32m1(vcol_count, row_count, vl);
                    const vint64m2_t vcnt64 = __riscv_vwadd_vx_i64m2(vcnt32, 0, vl);

                    const vint32m1_t vcur = __riscv_vle32_v_i32m1(row_cur + c, vl);
                    const vint32m1_t vcur_left = (c == block_col) ? __riscv_vslide1up_vx_i32m1(vcur, 0, vl)
                                                                 : __riscv_vle32_v_i32m1(row_cur + c - 1, vl);
                    const vint32m1_t vcur_right = (c + (int)vl == col_end) ? __riscv_vslide1down_vx_i32m1(vcur, 0, vl)
                                                                           : __riscv_vle32_v_i32m1(row_cur + c + 1, vl);

                    vint64m2_t vsum = __riscv_vwadd_vx_i64m2(vcur, 0, vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vcur_left, 0, vl), vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vcur_right, 0, vl), vl);

                    if (has_up) {
                        const vint32m1_t vup = __riscv_vle32_v_i32m1(row_up + c, vl);
                        const vint32m1_t vup_left = (c == block_col) ? __riscv_vslide1up_vx_i32m1(vup, 0, vl)
                                                                     : __riscv_vle32_v_i32m1(row_up + c - 1, vl);
                        const vint32m1_t vup_right = (c + (int)vl == col_end) ? __riscv_vslide1down_vx_i32m1(vup, 0, vl)
                                                                               : __riscv_vle32_v_i32m1(row_up + c + 1, vl);
                        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vup, 0, vl), vl);
                        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vup_left, 0, vl), vl);
                        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vup_right, 0, vl), vl);
                    }

                    if (has_dn) {
                        const vint32m1_t vdn = __riscv_vle32_v_i32m1(row_dn + c, vl);
                        const vint32m1_t vdn_left = (c == block_col) ? __riscv_vslide1up_vx_i32m1(vdn, 0, vl)
                                                                     : __riscv_vle32_v_i32m1(row_dn + c - 1, vl);
                        const vint32m1_t vdn_right = (c + (int)vl == col_end) ? __riscv_vslide1down_vx_i32m1(vdn, 0, vl)
                                                                               : __riscv_vle32_v_i32m1(row_dn + c + 1, vl);
                        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vdn, 0, vl), vl);
                        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vdn_left, 0, vl), vl);
                        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vdn_right, 0, vl), vl);
                    }

                    const vint64m2_t vavg64 = __riscv_vdiv_vv_i64m2(vsum, vcnt64, vl);
                    const vint32m1_t vavg32 = __riscv_vnclip_wx_i32m1(vavg64, 0, 0, vl);

                    const vint64m2_t vsrc64 = __riscv_vwadd_vx_i64m2(vcur, 0, vl);
                    const vint64m2_t vavg64_w = __riscv_vwadd_vx_i64m2(vavg32, 0, vl);
                    const vint64m2_t vblend_sum = __riscv_vadd_vv_i64m2(vsrc64, vavg64_w, vl);
                    const vint64m2_t vhalf64 = __riscv_vdiv_vx_i64m2(vblend_sum, 2, vl);
                    const vint32m1_t vhalf32 = __riscv_vnclip_wx_i32m1(vhalf64, 0, 0, vl);

                    const int base_t = off_r + (c - block_col);
                    const vint32m1_t vt = __riscv_vadd_vx_i32m1(vid_i, base_t, vl);
                    const vint32m1_t vrem = __riscv_vrem_vx_i32m1(vt, period, vl);
                    const vbool32_t mperiod = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

                    const vint32m1_t vblock = __riscv_vmv_v_x_i32m1(block_avg, vl);
                    const vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vhalf32, vblock, mperiod, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(dst + (size_t)r * (size_t)cols + (size_t)c), vout, vl);
                    c += (int)vl;
                }
            }

            block_col = col_end;
        }

        block_row = row_end;
    }

    return period;
}
