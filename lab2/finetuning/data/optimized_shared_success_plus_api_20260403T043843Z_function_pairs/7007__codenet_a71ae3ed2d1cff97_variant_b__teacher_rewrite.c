/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7007
 * Dataset record id: teacher::codenet_a71ae3ed2d1cff97_variant_b::grounded_direct_v1
 * sample_id: codenet_a71ae3ed2d1cff97_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int blocked_neighborhood_filter(const int *src, int rows, int cols, int src_stride,
                                int *dst, int dst_stride,
                                int *temp, int temp_stride,
                                int block_h, int block_w) {
    int changed = 0;
    if (!src || !dst || !temp || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int sum = 0;
                    int cnt = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = src + rr * src_stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += row_ptr[cc];
                            ++cnt;
                        }
                    }
                    temp[r * temp_stride + c] = sum / cnt;
                }
            }

            for (int r = br; r < r_end; ++r) {
                int *out_row = dst + r * dst_stride;
                int *tmp_row = temp + r * temp_stride;
                const int *src_row = src + r * src_stride;
                for (int c = bc; c < c_end; ++c) {
                    out_row[c] = tmp_row[c];
                    if (out_row[c] != src_row[c]) {
                        ++changed;
                    }
                }
            }
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_neighborhood_filter(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, int *temp, int temp_stride, int block_h, int block_w)
{
    if (!src || !dst || !temp || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int vert = r1 - r0 + 1;

                int interior_start = bc;
                if (interior_start < 1) interior_start = 1;
                int interior_end = c_end;
                int right_excl = cols - 1;
                if (interior_end > right_excl) interior_end = right_excl;

                for (int c = bc; c < interior_start; ++c) {
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;
                    int sum = 0;
                    int cnt = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = src + rr * src_stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += row_ptr[cc];
                            ++cnt;
                        }
                    }
                    temp[r * temp_stride + c] = sum / cnt;
                }

                if (interior_start < interior_end) {
                    const int *row_a = src + r0 * src_stride;
                    const int *row_b = src + r1 * src_stride;
                    const int *row_m = src + r * src_stride;
                    int cnt = vert * 3;

                    for (int c = interior_start; c < interior_end;) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        const int32_t *a32 = (const int32_t *)(row_a + c);
                        vint32m1_t va_l = __riscv_vle32_v_i32m1(a32 - 1, vl);
                        vint32m1_t va_c = __riscv_vle32_v_i32m1(a32, vl);
                        vint32m1_t va_r = __riscv_vle32_v_i32m1(a32 + 1, vl);
                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(va_l, va_c, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, va_r, vl);

                        if (vert == 3) {
                            const int32_t *m32 = (const int32_t *)(row_m + c);
                            vint32m1_t vm_l = __riscv_vle32_v_i32m1(m32 - 1, vl);
                            vint32m1_t vm_c = __riscv_vle32_v_i32m1(m32, vl);
                            vint32m1_t vm_r = __riscv_vle32_v_i32m1(m32 + 1, vl);
                            vint32m1_t vmsum = __riscv_vadd_vv_i32m1(vm_l, vm_c, vl);
                            vmsum = __riscv_vadd_vv_i32m1(vmsum, vm_r, vl);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vmsum, vl);
                        }

                        if (vert >= 2) {
                            const int32_t *b32 = (const int32_t *)(row_b + c);
                            vint32m1_t vb_l = __riscv_vle32_v_i32m1(b32 - 1, vl);
                            vint32m1_t vb_c = __riscv_vle32_v_i32m1(b32, vl);
                            vint32m1_t vb_r = __riscv_vle32_v_i32m1(b32 + 1, vl);
                            vint32m1_t vbsum = __riscv_vadd_vv_i32m1(vb_l, vb_c, vl);
                            vbsum = __riscv_vadd_vv_i32m1(vbsum, vb_r, vl);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vbsum, vl);
                        }

                        vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, cnt, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(temp + r * temp_stride + c), vavg, vl);
                        c += (int)vl;
                    }
                }

                for (int c = interior_end; c < c_end; ++c) {
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;
                    int sum = 0;
                    int cnt = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = src + rr * src_stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += row_ptr[cc];
                            ++cnt;
                        }
                    }
                    temp[r * temp_stride + c] = sum / cnt;
                }
            }

            for (int r = br; r < r_end; ++r) {
                int *out_row = dst + r * dst_stride;
                int *tmp_row = temp + r * temp_stride;
                const int *src_row = src + r * src_stride;

                for (int c = bc; c < c_end;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t vtmp = __riscv_vle32_v_i32m1((const int32_t *)(tmp_row + c), vl);
                    __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vtmp, vl);

                    vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);
                    vbool32_t mne = __riscv_vmsne_vv_i32m1_b32(vtmp, vsrc, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                    vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vzero, vone, mne, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vdelta, vl);

                    c += (int)vl;
                }
            }
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int changed = __riscv_vmv_x_s_i32m1_i32(vred);
    return changed;
}
