/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2367
 * Dataset record id: teacher::codenet_55f086b537c05f59_variant_b::grounded_direct_v1
 * sample_id: codenet_55f086b537c05f59_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_fp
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
int gauss_jordan_inverse_blocked(const double *a, double *inv, double *aug, int n, int block_cols) {
    if (!a || !inv || !aug || n <= 0) {
        return -1;
    }

    int width = 2 * n;
    int bc = block_cols > 0 ? block_cols : width;
    if (bc > width) {
        bc = width;
    }

    for (int i = 0; i < n; ++i) {
        int row_off = i * width;
        int src_off = i * n;
        for (int j = 0; j < n; ++j) {
            aug[row_off + j] = a[src_off + j];
        }
        for (int j = 0; j < n; ++j) {
            aug[row_off + n + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    for (int p = 0; p < n; ++p) {
        int pivot_row = p;
        double max_abs = aug[p * width + p];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }

        for (int r = p + 1; r < n; ++r) {
            double v = aug[r * width + p];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot_row = r;
            }
        }

        if (max_abs < 1e-12) {
            return -2;
        }

        if (pivot_row != p) {
            int a_off = p * width;
            int b_off = pivot_row * width;
            for (int c = 0; c < width; ++c) {
                double t = aug[a_off + c];
                aug[a_off + c] = aug[b_off + c];
                aug[b_off + c] = t;
            }
        }

        int p_off = p * width;
        double pivot = aug[p_off + p];
        for (int c0 = 0; c0 < width; c0 += bc) {
            int c1 = c0 + bc;
            if (c1 > width) {
                c1 = width;
            }
            for (int c = c0; c < c1; ++c) {
                aug[p_off + c] /= pivot;
            }
        }

        for (int r = 0; r < n; ++r) {
            if (r == p) {
                continue;
            }
            int r_off = r * width;
            double factor = aug[r_off + p];
            if (factor == 0.0) {
                continue;
            }

            for (int c0 = 0; c0 < width; c0 += bc) {
                int c1 = c0 + bc;
                if (c1 > width) {
                    c1 = width;
                }
                for (int c = c0; c < c1; ++c) {
                    aug[r_off + c] -= factor * aug[p_off + c];
                }
            }
            aug[r_off + p] = 0.0;
        }
    }

    for (int i = 0; i < n; ++i) {
        int src_off = i * width + n;
        int dst_off = i * n;
        for (int j = 0; j < n; ++j) {
            inv[dst_off + j] = aug[src_off + j];
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gauss_jordan_inverse_blocked(const double *a, double *inv, double *aug, int n, int block_cols) {
    if (!a || !inv || !aug || n <= 0) {
        return -1;
    }

    const int width = 2 * n;
    int bc = block_cols > 0 ? block_cols : width;
    if (bc > width) {
        bc = width;
    }

    const size_t n_sz = (size_t)n;
    const size_t width_sz = (size_t)width;

    for (int i = 0; i < n; ++i) {
        double *aug_row = aug + (size_t)i * width_sz;
        const double *a_row = a + (size_t)i * n_sz;

        size_t j = 0;
        while (j < n_sz) {
            size_t vl = __riscv_vsetvl_e64m1(n_sz - j);
            vfloat64m1_t v = __riscv_vle64_v_f64m1(a_row + j, vl);
            __riscv_vse64_v_f64m1(aug_row + j, v, vl);
            j += vl;
        }

        size_t k = 0;
        while (k < n_sz) {
            size_t vl = __riscv_vsetvl_e64m1(n_sz - k);
            vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
            __riscv_vse64_v_f64m1(aug_row + n_sz + k, vz, vl);
            k += vl;
        }
        aug_row[n_sz + (size_t)i] = 1.0;
    }

    for (int p = 0; p < n; ++p) {
        int pivot_row = p;
        double max_abs = aug[(size_t)p * width_sz + (size_t)p];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }

        for (int r = p + 1; r < n; ++r) {
            double v = aug[(size_t)r * width_sz + (size_t)p];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot_row = r;
            }
        }

        if (max_abs < 1e-12) {
            return -2;
        }

        if (pivot_row != p) {
            double *row_a = aug + (size_t)pivot_row * width_sz;
            double *row_b = aug + (size_t)p * width_sz;

            size_t c = 0;
            while (c < width_sz) {
                size_t vl = __riscv_vsetvl_e64m1(width_sz - c);
                vfloat64m1_t va = __riscv_vle64_v_f64m1(row_a + c, vl);
                vfloat64m1_t vb = __riscv_vle64_v_f64m1(row_b + c, vl);
                __riscv_vse64_v_f64m1(row_a + c, vb, vl);
                __riscv_vse64_v_f64m1(row_b + c, va, vl);
                c += vl;
            }
        }

        double *p_row = aug + (size_t)p * width_sz;
        const double pivot = p_row[p];

        for (int c0 = 0; c0 < width; c0 += bc) {
            int c1 = c0 + bc;
            if (c1 > width) {
                c1 = width;
            }

            size_t c = (size_t)c0;
            const size_t c1_sz = (size_t)c1;
            while (c < c1_sz) {
                size_t vl = __riscv_vsetvl_e64m1(c1_sz - c);
                vfloat64m1_t v = __riscv_vle64_v_f64m1(p_row + c, vl);
                v = __riscv_vfdiv_vf_f64m1(v, pivot, vl);
                __riscv_vse64_v_f64m1(p_row + c, v, vl);
                c += vl;
            }
        }

        for (int r = 0; r < n; ++r) {
            if (r == p) {
                continue;
            }
            double *r_row = aug + (size_t)r * width_sz;
            const double factor = r_row[p];
            if (factor == 0.0) {
                continue;
            }

            for (int c0 = 0; c0 < width; c0 += bc) {
                int c1 = c0 + bc;
                if (c1 > width) {
                    c1 = width;
                }

                size_t c = (size_t)c0;
                const size_t c1_sz = (size_t)c1;
                while (c < c1_sz) {
                    size_t vl = __riscv_vsetvl_e64m1(c1_sz - c);
                    vfloat64m1_t vr = __riscv_vle64_v_f64m1(r_row + c, vl);
                    vfloat64m1_t vp = __riscv_vle64_v_f64m1(p_row + c, vl);
                    vr = __riscv_vfmacc_vf_f64m1(vr, -factor, vp, vl);
                    __riscv_vse64_v_f64m1(r_row + c, vr, vl);
                    c += vl;
                }
            }
            r_row[p] = 0.0;
        }
    }

    for (int i = 0; i < n; ++i) {
        const double *src = aug + (size_t)i * width_sz + n_sz;
        double *dst = inv + (size_t)i * n_sz;

        size_t j = 0;
        while (j < n_sz) {
            size_t vl = __riscv_vsetvl_e64m1(n_sz - j);
            vfloat64m1_t v = __riscv_vle64_v_f64m1(src + j, vl);
            __riscv_vse64_v_f64m1(dst + j, v, vl);
            j += vl;
        }
    }

    return 0;
}
