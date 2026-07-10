/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2441
 * Dataset record id: teacher::codenet_586c93eb825a9530_variant_b::grounded_direct_v1
 * sample_id: codenet_586c93eb825a9530_variant_b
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
long long unique_row_neighborhood_score(const int *matrix, int rows, int cols) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    unsigned long long xor_hash = 0ULL;
    int r = 0;
    while (r < rows) {
        unsigned long long h = 1469598103934665603ULL;
        int c = 0;
        while (c < cols) {
            unsigned int mixed = (unsigned int)matrix[r * cols + c] + (unsigned int)(c * 2654435761u);
            h ^= (unsigned long long)mixed + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h *= 1099511628211ULL;
            c++;
        }
        xor_hash ^= h;
        r++;
    }

    int unique_row = -1;
    r = 0;
    while (r < rows) {
        unsigned long long h = 1469598103934665603ULL;
        int c = 0;
        while (c < cols) {
            unsigned int mixed = (unsigned int)matrix[r * cols + c] + (unsigned int)(c * 2654435761u);
            h ^= (unsigned long long)mixed + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h *= 1099511628211ULL;
            c++;
        }

        if (h == xor_hash) {
            int match_count = 0;
            int rr = 0;
            while (rr < rows) {
                int same = 1;
                c = 0;
                while (c < cols) {
                    if (matrix[r * cols + c] != matrix[rr * cols + c]) {
                        same = 0;
                        break;
                    }
                    c++;
                }
                if (same) {
                    match_count++;
                    if (match_count > 1) {
                        break;
                    }
                }
                rr++;
            }
            if (match_count == 1) {
                unique_row = r;
                break;
            }
        }
        r++;
    }

    if (unique_row < 0) {
        return 0;
    }

    long long score = 0;
    int c = 0;
    while (c < cols) {
        int center = matrix[unique_row * cols + c];
        int up = (unique_row > 0) ? matrix[(unique_row - 1) * cols + c] : center;
        int down = (unique_row + 1 < rows) ? matrix[(unique_row + 1) * cols + c] : center;
        int left = (c > 0) ? matrix[unique_row * cols + (c - 1)] : center;
        int right = (c + 1 < cols) ? matrix[unique_row * cols + (c + 1)] : center;
        score += (long long)center * 3 + up + down + left + right;
        c++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long unique_row_neighborhood_score(const int *matrix, int rows, int cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    unsigned long long xor_hash = 0ULL;
    int r = 0;
    while (r < rows) {
        unsigned long long h = 1469598103934665603ULL;
        int c = 0;
        while (c < cols) {
            unsigned int mixed = (unsigned int)matrix[r * cols + c] + (unsigned int)(c * 2654435761u);
            h ^= (unsigned long long)mixed + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h *= 1099511628211ULL;
            c++;
        }
        xor_hash ^= h;
        r++;
    }

    int unique_row = -1;
    r = 0;
    while (r < rows) {
        unsigned long long h = 1469598103934665603ULL;
        int c = 0;
        while (c < cols) {
            unsigned int mixed = (unsigned int)matrix[r * cols + c] + (unsigned int)(c * 2654435761u);
            h ^= (unsigned long long)mixed + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h *= 1099511628211ULL;
            c++;
        }

        if (h == xor_hash) {
            int match_count = 0;
            int rr = 0;
            while (rr < rows) {
                int same = 1;
                c = 0;
                while (c < cols) {
                    if (matrix[r * cols + c] != matrix[rr * cols + c]) {
                        same = 0;
                        break;
                    }
                    c++;
                }
                if (same) {
                    match_count++;
                    if (match_count > 1) {
                        break;
                    }
                }
                rr++;
            }
            if (match_count == 1) {
                unique_row = r;
                break;
            }
        }
        r++;
    }

    if (unique_row < 0) {
        return 0;
    }

    const int *row_ptr = matrix + unique_row * cols;
    const int *up_ptr = (unique_row > 0) ? (matrix + (unique_row - 1) * cols) : row_ptr;
    const int *down_ptr = (unique_row + 1 < rows) ? (matrix + (unique_row + 1) * cols) : row_ptr;

    long long score = 0;

    if (cols == 1) {
        long long center = (long long)row_ptr[0];
        long long up = (long long)up_ptr[0];
        long long down = (long long)down_ptr[0];
        score += center * 3LL + up + down + center + center;
        return score;
    }

    {
        long long center = (long long)row_ptr[0];
        long long up = (long long)up_ptr[0];
        long long down = (long long)down_ptr[0];
        long long left = center;
        long long right = (long long)row_ptr[1];
        score += center * 3LL + up + down + left + right;
    }

    int c = 1;
    int interior = cols - 2;
    if (interior > 0) {
        const int32_t *row32 = (const int32_t *)row_ptr;
        const int32_t *up32 = (const int32_t *)up_ptr;
        const int32_t *down32 = (const int32_t *)down_ptr;

        size_t vlmax = __riscv_vsetvl_e64m1((size_t)interior);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

        while (c < cols - 1) {
            int remain = (cols - 1) - c;
            size_t vl = __riscv_vsetvl_e64m1((size_t)remain);

            vint32mf2_t vcenter32 = __riscv_vle32_v_i32mf2(row32 + c, vl);
            vint32mf2_t vup32 = __riscv_vle32_v_i32mf2(up32 + c, vl);
            vint32mf2_t vdown32 = __riscv_vle32_v_i32mf2(down32 + c, vl);
            vint32mf2_t vleft32 = __riscv_vle32_v_i32mf2(row32 + c - 1, vl);
            vint32mf2_t vright32 = __riscv_vle32_v_i32mf2(row32 + c + 1, vl);

            vint64m1_t vcenter = __riscv_vsext_vf2_i64m1(vcenter32, vl);
            vint64m1_t vup = __riscv_vsext_vf2_i64m1(vup32, vl);
            vint64m1_t vdown = __riscv_vsext_vf2_i64m1(vdown32, vl);
            vint64m1_t vleft = __riscv_vsext_vf2_i64m1(vleft32, vl);
            vint64m1_t vright = __riscv_vsext_vf2_i64m1(vright32, vl);

            vint64m1_t vscore = __riscv_vadd_vv_i64m1(vcenter, vcenter, vl);
            vscore = __riscv_vadd_vv_i64m1(vscore, vcenter, vl);
            vscore = __riscv_vadd_vv_i64m1(vscore, vup, vl);
            vscore = __riscv_vadd_vv_i64m1(vscore, vdown, vl);
            vscore = __riscv_vadd_vv_i64m1(vscore, vleft, vl);
            vscore = __riscv_vadd_vv_i64m1(vscore, vright, vl);
            vacc = __riscv_vadd_vv_i64m1(vacc, vscore, vl);

            c += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
        score += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    {
        int last = cols - 1;
        long long center = (long long)row_ptr[last];
        long long up = (long long)up_ptr[last];
        long long down = (long long)down_ptr[last];
        long long left = (long long)row_ptr[last - 1];
        long long right = center;
        score += center * 3LL + up + down + left + right;
    }

    return score;
}
