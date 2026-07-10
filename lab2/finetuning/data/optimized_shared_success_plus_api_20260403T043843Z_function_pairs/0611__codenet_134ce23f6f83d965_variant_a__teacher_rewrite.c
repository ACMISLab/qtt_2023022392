/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0611
 * Dataset record id: teacher::codenet_134ce23f6f83d965_variant_a::typed_lane_retry_v1
 * sample_id: codenet_134ce23f6f83d965_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int has_right_triangle_triplet(const int *arr, int n) {
    for (int x = 0; x < n; x++) {
        int ax2 = arr[x] * arr[x];
        for (int y = 0; y < n; y++) {
            if (y == x) {
                continue;
            }
            int ay2 = arr[y] * arr[y];
            int sum = ax2 + ay2;
            for (int z = 0; z < n; z++) {
                if (z == x || z == y) {
                    continue;
                }
                if (sum == arr[z] * arr[z]) {
                    return 1;
                }
            }
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_right_triangle_triplet(const int *arr, int n)
{
    if (n <= 2) return 0;

    int squares[n];

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vle32_v_i32m8(arr + i, vl);
        vint32m8_t vsq = __riscv_vmul_vv_i32m8(v, v, vl);
        __riscv_vse32_v_i32m8(squares + i, vsq, vl);
        i += (int)vl;
    }

    int lstack[64];
    int rstack[64];
    int sp = 0;
    lstack[sp] = 0;
    rstack[sp] = n - 1;
    sp++;

    while (sp) {
        sp--;
        int lo = lstack[sp];
        int hi = rstack[sp];

        while (lo < hi) {
            if (hi - lo <= 16) {
                for (int i = lo + 1; i <= hi; ++i) {
                    int key = squares[i];
                    int j = i - 1;
                    while (j >= lo && squares[j] > key) {
                        squares[j + 1] = squares[j];
                        --j;
                    }
                    squares[j + 1] = key;
                }
                break;
            }

            int mid = lo + ((hi - lo) >> 1);
            int a = squares[lo];
            int b = squares[mid];
            int c = squares[hi];
            int pivot;
            if (a < b) {
                pivot = (b < c) ? b : ((a < c) ? c : a);
            } else {
                pivot = (a < c) ? a : ((b < c) ? c : b);
            }

            int i = lo;
            int j = hi;
            while (1) {
                while (squares[i] < pivot) ++i;
                while (squares[j] > pivot) --j;
                if (i >= j) break;
                int tmp = squares[i];
                squares[i] = squares[j];
                squares[j] = tmp;
                ++i;
                --j;
            }

            int left_lo = lo;
            int left_hi = j;
            int right_lo = j + 1;
            int right_hi = hi;

            int left_len = left_hi - left_lo;
            int right_len = right_hi - right_lo;
            if (left_len < right_len) {
                if (right_lo < right_hi) {
                    lstack[sp] = right_lo;
                    rstack[sp] = right_hi;
                    sp++;
                }
                lo = left_lo;
                hi = left_hi;
            } else {
                if (left_lo < left_hi) {
                    lstack[sp] = left_lo;
                    rstack[sp] = left_hi;
                    sp++;
                }
                lo = right_lo;
                hi = right_hi;
            }
        }
    }

    for (int k = n - 1; k >= 2; --k) {
        int target = squares[k];
        int i = 0;
        int j = k - 1;
        while (i < j) {
            int sum = squares[i] + squares[j];
            if (sum == target) return 1;
            if (sum < target) {
                ++i;
            } else {
                --j;
            }
        }
    }

    return 0;
}
