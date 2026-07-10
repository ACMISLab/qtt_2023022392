/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3263
 * Dataset record id: teacher::codenet_7b58d7ddc03c4fd1_variant_b::grounded_direct_v1
 * sample_id: codenet_7b58d7ddc03c4fd1_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void block_pivot_neighborhood_accumulate(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0)
        return;

    int br = 0;
    while (br < rows) {
        int br_end = br + block_h;
        if (br_end > rows)
            br_end = rows;

        int bc = 0;
        while (bc < cols) {
            int bc_end = bc + block_w;
            if (bc_end > cols)
                bc_end = cols;

            int center_r = br + (br_end - br) / 2;
            int center_c = bc + (bc_end - bc) / 2;
            int pivot = src[center_r * cols + center_c];

            int r = br;
            while (r < br_end) {
                int c = bc;
                while (c < bc_end) {
                    int sum = 0;
                    int cnt = 0;

                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    int v = src[rr * cols + cc];
                                    sum += (v >= pivot) ? v : -v;
                                    cnt++;
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    dst[r * cols + c] = (cnt > 0) ? (sum / cnt) : 0;
                    c++;
                }
                r++;
            }

            bc = bc_end;
        }

        br = br_end;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_pivot_neighborhood_accumulate(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0)
        return;

    int br = 0;
    while (br < rows) {
        int br_end = br + block_h;
        if (br_end > rows)
            br_end = rows;

        int bc = 0;
        while (bc < cols) {
            int bc_end = bc + block_w;
            if (bc_end > cols)
                bc_end = cols;

            int center_r = br + (br_end - br) / 2;
            int center_c = bc + (bc_end - bc) / 2;
            int pivot = src[center_r * cols + center_c];

            int r = br;
            while (r < br_end) {
                int interior_start = bc < 1 ? 1 : bc;
                int interior_end = bc_end > (cols - 1) ? (cols - 1) : bc_end; /* exclusive */

                int c = bc;
                while (c < interior_start) {
                    int sum = 0;
                    int cnt = 0;
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    int v = src[rr * cols + cc];
                                    sum += (v >= pivot) ? v : -v;
                                    cnt++;
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }
                    dst[r * cols + c] = (cnt > 0) ? (sum / cnt) : 0;
                    c++;
                }

                c = interior_start;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    const int cnt_rows = 1 + (r > 0) + (r + 1 < rows);
                    const int cnt = cnt_rows * 3;

                    const int32_t *row_m1 = (r > 0) ? (const int32_t *)(src + (r - 1) * cols) : (const int32_t *)0;
                    const int32_t *row_0 = (const int32_t *)(src + r * cols);
                    const int32_t *row_p1 =
                        (r + 1 < rows) ? (const int32_t *)(src + (r + 1) * cols) : (const int32_t *)0;

                    if (row_m1) {
                        const int32_t *base = row_m1 + c;
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(base - 1, vl);
                        vint32m1_t vmid = __riscv_vle32_v_i32m1(base, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(base + 1, vl);

                        vleft = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(vleft, vl), vleft,
                                                        __riscv_vmsge_vx_i32m1_b32(vleft, pivot, vl), vl);
                        vmid = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(vmid, vl), vmid,
                                                       __riscv_vmsge_vx_i32m1_b32(vmid, pivot, vl), vl);
                        vright = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(vright, vl), vright,
                                                         __riscv_vmsge_vx_i32m1_b32(vright, pivot, vl), vl);

                        vint32m1_t vrow = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                        vrow = __riscv_vadd_vv_i32m1(vrow, vright, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                    }

                    {
                        const int32_t *base = row_0 + c;
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(base - 1, vl);
                        vint32m1_t vmid = __riscv_vle32_v_i32m1(base, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(base + 1, vl);

                        vleft = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(vleft, vl), vleft,
                                                        __riscv_vmsge_vx_i32m1_b32(vleft, pivot, vl), vl);
                        vmid = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(vmid, vl), vmid,
                                                       __riscv_vmsge_vx_i32m1_b32(vmid, pivot, vl), vl);
                        vright = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(vright, vl), vright,
                                                         __riscv_vmsge_vx_i32m1_b32(vright, pivot, vl), vl);

                        vint32m1_t vrow = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                        vrow = __riscv_vadd_vv_i32m1(vrow, vright, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                    }

                    if (row_p1) {
                        const int32_t *base = row_p1 + c;
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(base - 1, vl);
                        vint32m1_t vmid = __riscv_vle32_v_i32m1(base, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(base + 1, vl);

                        vleft = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(vleft, vl), vleft,
                                                        __riscv_vmsge_vx_i32m1_b32(vleft, pivot, vl), vl);
                        vmid = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(vmid, vl), vmid,
                                                       __riscv_vmsge_vx_i32m1_b32(vmid, pivot, vl), vl);
                        vright = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(vright, vl), vright,
                                                         __riscv_vmsge_vx_i32m1_b32(vright, pivot, vl), vl);

                        vint32m1_t vrow = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                        vrow = __riscv_vadd_vv_i32m1(vrow, vright, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                    }

                    vint32m1_t vout = __riscv_vdiv_vx_i32m1(vsum, cnt, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + c), vout, vl);

                    c += (int)vl;
                }

                while (c < bc_end) {
                    int sum = 0;
                    int cnt = 0;
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    int v = src[rr * cols + cc];
                                    sum += (v >= pivot) ? v : -v;
                                    cnt++;
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }
                    dst[r * cols + c] = (cnt > 0) ? (sum / cnt) : 0;
                    c++;
                }

                r++;
            }

            bc = bc_end;
        }

        br = br_end;
    }
}
