/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4878
 * Dataset record id: teacher::codenet_bee94ed2e4e0a59c_variant_a::grounded_direct_v1
 * sample_id: codenet_bee94ed2e4e0a59c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int normalize_fixed_point_rows(int *buf, int rows, int row_len, int sep_marker, long long *sum_after_sep)
{
    int r = 0;
    int inserted = 0;
    long long acc = 0;

    if (buf == 0 || sum_after_sep == 0 || rows <= 0 || row_len <= 0) {
        return 0;
    }

    while (r < rows) {
        int base = r * row_len;
        int cnt = 0;

        while (cnt < row_len && buf[base + cnt] != sep_marker) {
            cnt++;
        }

        if (cnt == row_len) {
            int pos = row_len - 5;
            if (pos < 0) {
                pos = 0;
            }
            while (pos < row_len) {
                buf[base + pos] = 0;
                acc += buf[base + pos];
                pos++;
            }
            inserted++;
        } else {
            int pos = cnt + 1;
            int end = cnt + 6;
            if (end > row_len) {
                end = row_len;
            }
            while (pos < end) {
                if (buf[base + pos] < 0) {
                    buf[base + pos] = 0;
                }
                acc += buf[base + pos];
                pos++;
            }
        }

        r++;
    }

    *sum_after_sep = acc;
    return inserted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_fixed_point_rows(int *buf, int rows, int row_len, int sep_marker, long long *sum_after_sep)
{
    int r = 0;
    int inserted = 0;
    long long acc = 0;

    if (buf == 0 || sum_after_sep == 0 || rows <= 0 || row_len <= 0) {
        return 0;
    }

    while (r < rows) {
        int *row_ptr = buf + r * row_len;
        int cnt = row_len;
        int i = 0;

        while (i < row_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(row_len - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + i), vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, sep_marker, vl);
            long idx = __riscv_vfirst_m_b32(m, vl);
            if (idx >= 0) {
                cnt = i + (int)idx;
                break;
            }
            i += (int)vl;
        }

        if (cnt == row_len) {
            int pos = row_len - 5;
            if (pos < 0) {
                pos = 0;
            }

            int n = row_len - pos;
            int done = 0;
            while (done < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - done));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row_ptr + pos + done), vz, vl);
                done += (int)vl;
            }

            inserted++;
        } else {
            int pos = cnt + 1;
            int end = cnt + 6;
            if (end > row_len) {
                end = row_len;
            }

            while (pos < end) {
                if (row_ptr[pos] < 0) {
                    row_ptr[pos] = 0;
                }
                acc += row_ptr[pos];
                pos++;
            }
        }

        r++;
    }

    *sum_after_sep = acc;
    return inserted;
}
