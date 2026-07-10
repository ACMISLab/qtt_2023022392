/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3780
 * Dataset record id: teacher::codenet_9154af53f397a3e0_variant_b::grounded_direct_v1
 * sample_id: codenet_9154af53f397a3e0_variant_b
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
void tiled_neighbor_gcd(const int *src, int *dst, int rows, int cols, int stride) {
    int tile_r = 0;
    while (tile_r < rows) {
        int tile_c = 0;
        while (tile_c < cols) {
            int r = tile_r;
            while (r < tile_r + 2 && r < rows) {
                int c = tile_c;
                while (c < tile_c + 2 && c < cols) {
                    int idx = r * stride + c;
                    int self = src[idx];
                    int neigh_sum = 0;

                    if (r > tile_r) {
                        neigh_sum += src[(r - 1) * stride + c];
                    }
                    if (r + 1 < tile_r + 2 && r + 1 < rows) {
                        neigh_sum += src[(r + 1) * stride + c];
                    }
                    if (c > tile_c) {
                        neigh_sum += src[r * stride + (c - 1)];
                    }
                    if (c + 1 < tile_c + 2 && c + 1 < cols) {
                        neigh_sum += src[r * stride + (c + 1)];
                    }

                    int a = (self < 0) ? -self : self;
                    int b = (neigh_sum < 0) ? -neigh_sum : neigh_sum;

                    if (a == 0 && b == 0) {
                        dst[idx] = 0;
                    } else if (a == 0) {
                        dst[idx] = b;
                    } else if (b == 0) {
                        dst[idx] = a;
                    } else {
                        while (a != b) {
                            if (a > b) {
                                a -= b;
                            } else {
                                b -= a;
                            }
                        }
                        dst[idx] = a;
                    }

                    c++;
                }
                r++;
            }
            tile_c += 2;
        }
        tile_r += 2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighbor_gcd(const int *src, int *dst, int rows, int cols, int stride)
{
    long byte_stride2 = 2L * (long)sizeof(int);

    for (int r = 0; r < rows; ++r) {
        int row_base = r * stride;
        int has_up = (r & 1);
        int has_down = ((r & 1) == 0) && (r + 1 < rows);

        int pair_count = cols / 2;
        int pair = 0;
        while (pair < pair_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - pair));
            int c0 = pair * 2;

            const int *src_even_ptr = src + row_base + c0;
            const int *src_odd_ptr = src + row_base + c0 + 1;

            vint32m1_t self_even = __riscv_vlse32_v_i32m1(src_even_ptr, byte_stride2, vl);
            vint32m1_t self_odd = __riscv_vlse32_v_i32m1(src_odd_ptr, byte_stride2, vl);

            vint32m1_t neigh_even = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t neigh_odd = __riscv_vmv_v_x_i32m1(0, vl);

            if (has_up) {
                const int *up_even_ptr = src + (r - 1) * stride + c0;
                const int *up_odd_ptr = up_even_ptr + 1;
                vint32m1_t up_even = __riscv_vlse32_v_i32m1(up_even_ptr, byte_stride2, vl);
                vint32m1_t up_odd = __riscv_vlse32_v_i32m1(up_odd_ptr, byte_stride2, vl);
                neigh_even = __riscv_vadd_vv_i32m1(neigh_even, up_even, vl);
                neigh_odd = __riscv_vadd_vv_i32m1(neigh_odd, up_odd, vl);
            }

            if (has_down) {
                const int *down_even_ptr = src + (r + 1) * stride + c0;
                const int *down_odd_ptr = down_even_ptr + 1;
                vint32m1_t down_even = __riscv_vlse32_v_i32m1(down_even_ptr, byte_stride2, vl);
                vint32m1_t down_odd = __riscv_vlse32_v_i32m1(down_odd_ptr, byte_stride2, vl);
                neigh_even = __riscv_vadd_vv_i32m1(neigh_even, down_even, vl);
                neigh_odd = __riscv_vadd_vv_i32m1(neigh_odd, down_odd, vl);
            }

            vint32m1_t right = __riscv_vlse32_v_i32m1(src_even_ptr + 1, byte_stride2, vl);
            vint32m1_t left = __riscv_vlse32_v_i32m1(src_odd_ptr - 1, byte_stride2, vl);
            neigh_even = __riscv_vadd_vv_i32m1(neigh_even, right, vl);
            neigh_odd = __riscv_vadd_vv_i32m1(neigh_odd, left, vl);

            vbool32_t self_neg = __riscv_vmslt_vx_i32m1_b32(self_even, 0, vl);
            vint32m1_t self_negv = __riscv_vneg_v_i32m1(self_even, vl);
            vint32m1_t a_even = __riscv_vmerge_vvm_i32m1(self_even, self_negv, self_neg, vl);

            vbool32_t neigh_neg = __riscv_vmslt_vx_i32m1_b32(neigh_even, 0, vl);
            vint32m1_t neigh_negv = __riscv_vneg_v_i32m1(neigh_even, vl);
            vint32m1_t b_even = __riscv_vmerge_vvm_i32m1(neigh_even, neigh_negv, neigh_neg, vl);

            vbool32_t a_even_nz = __riscv_vmsne_vx_i32m1_b32(a_even, 0, vl);
            vbool32_t b_even_nz = __riscv_vmsne_vx_i32m1_b32(b_even, 0, vl);
            vbool32_t active_even = __riscv_vmand_mm_b32(a_even_nz, b_even_nz, vl);

            vint32m1_t sum_even = __riscv_vadd_vv_i32m1(a_even, b_even, vl);
            vint32m1_t gcd_a_even = a_even;
            vint32m1_t gcd_b_even = b_even;
            vbool32_t iter_even = active_even;
            while (__riscv_vcpop_m_b32(iter_even, vl) != 0) {
                vint32m1_t rem = __riscv_vrem_vv_i32m1_m(iter_even, gcd_a_even, gcd_b_even, vl);
                gcd_a_even = __riscv_vmerge_vvm_i32m1(gcd_a_even, gcd_b_even, iter_even, vl);
                gcd_b_even = __riscv_vmerge_vvm_i32m1(gcd_b_even, rem, iter_even, vl);
                vbool32_t b_nz = __riscv_vmsne_vx_i32m1_b32(gcd_b_even, 0, vl);
                iter_even = __riscv_vmand_mm_b32(iter_even, b_nz, vl);
            }

            vint32m1_t out_even = __riscv_vmerge_vvm_i32m1(sum_even, gcd_a_even, active_even, vl);

            self_neg = __riscv_vmslt_vx_i32m1_b32(self_odd, 0, vl);
            self_negv = __riscv_vneg_v_i32m1(self_odd, vl);
            vint32m1_t a_odd = __riscv_vmerge_vvm_i32m1(self_odd, self_negv, self_neg, vl);

            neigh_neg = __riscv_vmslt_vx_i32m1_b32(neigh_odd, 0, vl);
            neigh_negv = __riscv_vneg_v_i32m1(neigh_odd, vl);
            vint32m1_t b_odd = __riscv_vmerge_vvm_i32m1(neigh_odd, neigh_negv, neigh_neg, vl);

            vbool32_t a_odd_nz = __riscv_vmsne_vx_i32m1_b32(a_odd, 0, vl);
            vbool32_t b_odd_nz = __riscv_vmsne_vx_i32m1_b32(b_odd, 0, vl);
            vbool32_t active_odd = __riscv_vmand_mm_b32(a_odd_nz, b_odd_nz, vl);

            vint32m1_t sum_odd = __riscv_vadd_vv_i32m1(a_odd, b_odd, vl);
            vint32m1_t gcd_a_odd = a_odd;
            vint32m1_t gcd_b_odd = b_odd;
            vbool32_t iter_odd = active_odd;
            while (__riscv_vcpop_m_b32(iter_odd, vl) != 0) {
                vint32m1_t rem = __riscv_vrem_vv_i32m1_m(iter_odd, gcd_a_odd, gcd_b_odd, vl);
                gcd_a_odd = __riscv_vmerge_vvm_i32m1(gcd_a_odd, gcd_b_odd, iter_odd, vl);
                gcd_b_odd = __riscv_vmerge_vvm_i32m1(gcd_b_odd, rem, iter_odd, vl);
                vbool32_t b_nz = __riscv_vmsne_vx_i32m1_b32(gcd_b_odd, 0, vl);
                iter_odd = __riscv_vmand_mm_b32(iter_odd, b_nz, vl);
            }

            vint32m1_t out_odd = __riscv_vmerge_vvm_i32m1(sum_odd, gcd_a_odd, active_odd, vl);

            __riscv_vsse32_v_i32m1(dst + row_base + c0, byte_stride2, out_even, vl);
            __riscv_vsse32_v_i32m1(dst + row_base + c0 + 1, byte_stride2, out_odd, vl);

            pair += (int)vl;
        }

        if (cols & 1) {
            int c = cols - 1;
            int idx = row_base + c;
            int self = src[idx];
            int neigh_sum = 0;

            if (has_up) {
                neigh_sum += src[(r - 1) * stride + c];
            }
            if (has_down) {
                neigh_sum += src[(r + 1) * stride + c];
            }

            int a = (self < 0) ? -self : self;
            int b = (neigh_sum < 0) ? -neigh_sum : neigh_sum;

            if (a == 0 && b == 0) {
                dst[idx] = 0;
            } else if (a == 0) {
                dst[idx] = b;
            } else if (b == 0) {
                dst[idx] = a;
            } else {
                while (a != b) {
                    if (a > b) {
                        a -= b;
                    } else {
                        b -= a;
                    }
                }
                dst[idx] = a;
            }
        }
    }
}
