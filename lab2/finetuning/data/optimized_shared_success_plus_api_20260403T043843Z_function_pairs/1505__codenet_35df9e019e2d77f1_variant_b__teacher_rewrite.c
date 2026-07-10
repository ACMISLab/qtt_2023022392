/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1505
 * Dataset record id: teacher::codenet_35df9e019e2d77f1_variant_b::grounded_direct_v1
 * sample_id: codenet_35df9e019e2d77f1_variant_b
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
void prime_sieve_neighborhood_score(const int *matrix, int rows, int cols, int max_value,
                                    unsigned char *isprime, int *prime_prefix,
                                    int *integral, int *scores) {
    if (!matrix || !isprime || !prime_prefix || !integral || !scores || rows <= 0 || cols <= 0 || max_value < 1) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        isprime[i] = 1;
    }
    isprime[0] = 0;
    if (max_value >= 1) {
        isprime[1] = 0;
    }

    prime_prefix[0] = 0;
    if (max_value >= 1) {
        prime_prefix[1] = 0;
    }

    for (int i = 2; i <= max_value; ++i) {
        if (isprime[i]) {
            prime_prefix[i] = prime_prefix[i - 1] + 1;
            for (int j = i + i; j <= max_value; j += i) {
                isprime[j] = 0;
            }
        } else {
            prime_prefix[i] = prime_prefix[i - 1];
        }
    }

    int stride = cols + 1;
    for (int c = 0; c <= cols; ++c) {
        integral[c] = 0;
    }

    for (int r = 1; r <= rows; ++r) {
        integral[r * stride] = 0;
        int row_acc = 0;
        for (int c = 1; c <= cols; ++c) {
            int v = matrix[(r - 1) * cols + (c - 1)];
            int prime_flag = (v >= 0 && v <= max_value && isprime[v]) ? 1 : 0;
            row_acc += prime_flag;
            integral[r * stride + c] = integral[(r - 1) * stride + c] + row_acc;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int top = (r > 0) ? (r - 1) : 0;
            int left = (c > 0) ? (c - 1) : 0;
            int bottom = (r + 1 < rows) ? (r + 1) : (rows - 1);
            int right = (c + 1 < cols) ? (c + 1) : (cols - 1);

            int neighborhood =
                integral[(bottom + 1) * stride + (right + 1)] -
                integral[top * stride + (right + 1)] -
                integral[(bottom + 1) * stride + left] +
                integral[top * stride + left];

            int v = matrix[r * cols + c];
            int rank = (v >= 0 && v <= max_value) ? prime_prefix[v] : 0;
            scores[r * cols + c] = neighborhood + rank;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_sieve_neighborhood_score(const int *matrix, int rows, int cols, int max_value, unsigned char *isprime, int *prime_prefix, int *integral, int *scores)
{
    if (!matrix || !isprime || !prime_prefix || !integral || !scores || rows <= 0 || cols <= 0 || max_value < 1) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        isprime[i] = 1;
    }
    isprime[0] = 0;
    if (max_value >= 1) {
        isprime[1] = 0;
    }

    prime_prefix[0] = 0;
    if (max_value >= 1) {
        prime_prefix[1] = 0;
    }

    for (int i = 2; i <= max_value; ++i) {
        if (isprime[i]) {
            prime_prefix[i] = prime_prefix[i - 1] + 1;
            for (int j = i + i; j <= max_value; j += i) {
                isprime[j] = 0;
            }
        } else {
            prime_prefix[i] = prime_prefix[i - 1];
        }
    }

    int stride = cols + 1;

    for (int c = 0; c <= cols;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)((cols + 1) - c));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(integral + c), vz, vl);
        c += (int)vl;
    }

    for (int r = 1; r <= rows; ++r) {
        integral[r * stride] = 0;
        int row_acc = 0;
        for (int c = 1; c <= cols; ++c) {
            int v = matrix[(r - 1) * cols + (c - 1)];
            int prime_flag = (v >= 0 && v <= max_value && isprime[v]) ? 1 : 0;
            row_acc += prime_flag;
            integral[r * stride + c] = integral[(r - 1) * stride + c] + row_acc;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int top = (r > 0) ? (r - 1) : 0;
        int bottom = (r + 1 < rows) ? (r + 1) : (rows - 1);

        const int *Ibot = integral + (bottom + 1) * stride;
        const int *Itop = integral + top * stride;

        const int *mrow = matrix + r * cols;
        int *srow = scores + r * cols;

        {
            int c = 0;
            int left = 0;
            int right = (cols > 1) ? 1 : 0;
            int neighborhood = Ibot[right + 1] - Itop[right + 1] - Ibot[left] + Itop[left];
            int v = mrow[c];
            int rank = (v >= 0 && v <= max_value) ? prime_prefix[v] : 0;
            srow[c] = neighborhood + rank;
        }

        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t ib_r = __riscv_vle32_v_i32m1((const int32_t *)(Ibot + c + 2), vl);
                vint32m1_t it_r = __riscv_vle32_v_i32m1((const int32_t *)(Itop + c + 2), vl);
                vint32m1_t ib_l = __riscv_vle32_v_i32m1((const int32_t *)(Ibot + c - 1), vl);
                vint32m1_t it_l = __riscv_vle32_v_i32m1((const int32_t *)(Itop + c - 1), vl);

                vint32m1_t diff_r = __riscv_vsub_vv_i32m1(ib_r, it_r, vl);
                vint32m1_t diff_l = __riscv_vsub_vv_i32m1(ib_l, it_l, vl);
                vint32m1_t neighborhood = __riscv_vsub_vv_i32m1(diff_r, diff_l, vl);

                vuint32m1_t vu = __riscv_vle32_v_u32m1((const uint32_t *)(mrow + c), vl);
                vbool32_t in_range = __riscv_vmsleu_vx_u32m1_b32(vu, (uint32_t)max_value, vl);

                vuint32m1_t vidx = __riscv_vsll_vx_u32m1(vu, 2, vl);
                vbool32_t out_range = __riscv_vmnot_m_b32(in_range, vl);
                vidx = __riscv_vmerge_vxm_u32m1(vidx, 0, out_range, vl);

                vint32m1_t vrank = __riscv_vloxei32_v_i32m1((const int32_t *)prime_prefix, vidx, vl);
                vint32m1_t vscore = __riscv_vadd_vv_i32m1(neighborhood, vrank, vl);
                __riscv_vse32_v_i32m1((int32_t *)(srow + c), vscore, vl);

                c += (int)vl;
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int left = (c > 0) ? (c - 1) : 0;
            int right = cols - 1;
            int neighborhood = Ibot[right + 1] - Itop[right + 1] - Ibot[left] + Itop[left];
            int v = mrow[c];
            int rank = (v >= 0 && v <= max_value) ? prime_prefix[v] : 0;
            srow[c] = neighborhood + rank;
        }
    }
}
