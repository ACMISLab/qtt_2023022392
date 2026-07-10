/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6784
 * Dataset record id: teacher::codenet_4a133cd2e4cdfde7_variant_b::grounded_direct_v1
 * sample_id: codenet_4a133cd2e4cdfde7_variant_b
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
int find_target_in_matrix_window(const int *matrix, int rows, int cols, int target, int absolutePrecision) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (absolutePrecision < 1) {
        absolutePrecision = 1;
    }

    int top = 0;
    int bottom = rows - 1;
    int left = 0;
    int right = cols - 1;

    while (1) {
        if (top > bottom || left > right) {
            return -1;
        }

        int height = bottom - top + 1;
        int width = right - left + 1;
        long long area = (long long)height * (long long)width;

        if (area <= (long long)absolutePrecision) {
            for (int r = top; r <= bottom; ++r) {
                for (int c = left; c <= right; ++c) {
                    if (matrix[r * cols + c] == target) {
                        return r * cols + c;
                    }
                }
            }
            return -1;
        }

        for (int c = left; c <= right; ++c) {
            if (matrix[top * cols + c] == target) {
                return top * cols + c;
            }
        }
        if (bottom != top) {
            for (int c = left; c <= right; ++c) {
                if (matrix[bottom * cols + c] == target) {
                    return bottom * cols + c;
                }
            }
        }
        for (int r = top + 1; r < bottom; ++r) {
            if (matrix[r * cols + left] == target) {
                return r * cols + left;
            }
        }
        if (right != left) {
            for (int r = top + 1; r < bottom; ++r) {
                if (matrix[r * cols + right] == target) {
                    return r * cols + right;
                }
            }
        }

        long long topSum = 0;
        long long bottomSum = 0;
        long long leftSum = 0;
        long long rightSum = 0;

        for (int c = left; c <= right; ++c) {
            topSum += matrix[top * cols + c];
            bottomSum += matrix[bottom * cols + c];
        }
        for (int r = top; r <= bottom; ++r) {
            leftSum += matrix[r * cols + left];
            rightSum += matrix[r * cols + right];
        }

        long long topAvg = topSum / width;
        long long bottomAvg = bottomSum / width;
        long long leftAvg = leftSum / height;
        long long rightAvg = rightSum / height;

        long long topDiff = (topAvg >= target) ? (topAvg - target) : ((long long)target - topAvg);
        long long bottomDiff = (bottomAvg >= target) ? (bottomAvg - target) : ((long long)target - bottomAvg);
        long long leftDiff = (leftAvg >= target) ? (leftAvg - target) : ((long long)target - leftAvg);
        long long rightDiff = (rightAvg >= target) ? (rightAvg - target) : ((long long)target - rightAvg);

        int removeSide = 0;
        long long removeDiff = topDiff;

        if (bottomDiff > removeDiff) {
            removeDiff = bottomDiff;
            removeSide = 1;
        }
        if (leftDiff > removeDiff) {
            removeDiff = leftDiff;
            removeSide = 2;
        }
        if (rightDiff > removeDiff) {
            removeSide = 3;
        }

        if (removeSide == 0) {
            ++top;
        } else if (removeSide == 1) {
            --bottom;
        } else if (removeSide == 2) {
            ++left;
        } else {
            --right;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_target_in_matrix_window(const int *matrix, int rows, int cols, int target, int absolutePrecision)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (absolutePrecision < 1) {
        absolutePrecision = 1;
    }

    int top = 0;
    int bottom = rows - 1;
    int left = 0;
    int right = cols - 1;

    while (1) {
        if (top > bottom || left > right) {
            return -1;
        }

        int height = bottom - top + 1;
        int width = right - left + 1;
        long long area = (long long)height * (long long)width;

        if (area <= (long long)absolutePrecision) {
            for (int r = top; r <= bottom; ++r) {
                for (int c = left; c <= right; ++c) {
                    if (matrix[r * cols + c] == target) {
                        return r * cols + c;
                    }
                }
            }
            return -1;
        }

        for (int c = left; c <= right; ++c) {
            if (matrix[top * cols + c] == target) {
                return top * cols + c;
            }
        }

        if (bottom != top) {
            for (int c = left; c <= right; ++c) {
                if (matrix[bottom * cols + c] == target) {
                    return bottom * cols + c;
                }
            }
        }

        for (int r = top + 1; r < bottom; ++r) {
            if (matrix[r * cols + left] == target) {
                return r * cols + left;
            }
        }

        if (right != left) {
            for (int r = top + 1; r < bottom; ++r) {
                if (matrix[r * cols + right] == target) {
                    return r * cols + right;
                }
            }
        }

        long long topSum = 0;
        long long bottomSum = 0;
        long long leftSum = 0;
        long long rightSum = 0;

        {
            int topBase = top * cols + left;
            int bottomBase = bottom * cols + left;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vint64m2_t vTopAcc = __riscv_vmv_v_x_i64m2(0, vlmax);
            vint64m2_t vBottomAcc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int offset = 0; offset < width;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(width - offset));
                vint32m1_t vTop = __riscv_vle32_v_i32m1((const int32_t *)(matrix + topBase + offset), vl);
                vint32m1_t vBottom = __riscv_vle32_v_i32m1((const int32_t *)(matrix + bottomBase + offset), vl);
                vint64m2_t vwTop = __riscv_vwadd_vx_i64m2(vTop, 0, vl);
                vint64m2_t vwBottom = __riscv_vwadd_vx_i64m2(vBottom, 0, vl);
                vTopAcc = __riscv_vadd_vv_i64m2(vTopAcc, vwTop, vl);
                vBottomAcc = __riscv_vadd_vv_i64m2(vBottomAcc, vwBottom, vl);
                offset += (int)vl;
            }

            vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t topRed = __riscv_vredsum_vs_i64m2_i64m1(vTopAcc, z, vlmax);
            vint64m1_t bottomRed = __riscv_vredsum_vs_i64m2_i64m1(vBottomAcc, z, vlmax);
            long topS, bottomS;
            __riscv_vse64_v_i64m1(&topS, topRed, 1);
            __riscv_vse64_v_i64m1(&bottomS, bottomRed, 1);
            topSum = (long long)topS;
            bottomSum = (long long)bottomS;
        }

        {
            ptrdiff_t byte_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)height);
            vint64m2_t vLeftAcc = __riscv_vmv_v_x_i64m2(0, vlmax);
            vint64m2_t vRightAcc = __riscv_vmv_v_x_i64m2(0, vlmax);

            const int32_t *leftBase = (const int32_t *)(matrix + top * cols + left);
            const int32_t *rightBase = (const int32_t *)(matrix + top * cols + right);
            for (int p = 0; p < height;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(height - p));
                vint32m1_t vLeft = __riscv_vlse32_v_i32m1(leftBase + (ptrdiff_t)p * (ptrdiff_t)cols, byte_stride, vl);
                vint32m1_t vRight = __riscv_vlse32_v_i32m1(rightBase + (ptrdiff_t)p * (ptrdiff_t)cols, byte_stride, vl);
                vint64m2_t vwLeft = __riscv_vwadd_vx_i64m2(vLeft, 0, vl);
                vint64m2_t vwRight = __riscv_vwadd_vx_i64m2(vRight, 0, vl);
                vLeftAcc = __riscv_vadd_vv_i64m2(vLeftAcc, vwLeft, vl);
                vRightAcc = __riscv_vadd_vv_i64m2(vRightAcc, vwRight, vl);
                p += (int)vl;
            }

            vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t leftRed = __riscv_vredsum_vs_i64m2_i64m1(vLeftAcc, z, vlmax);
            vint64m1_t rightRed = __riscv_vredsum_vs_i64m2_i64m1(vRightAcc, z, vlmax);
            long leftS, rightS;
            __riscv_vse64_v_i64m1(&leftS, leftRed, 1);
            __riscv_vse64_v_i64m1(&rightS, rightRed, 1);
            leftSum = (long long)leftS;
            rightSum = (long long)rightS;
        }

        long long topAvg = topSum / width;
        long long bottomAvg = bottomSum / width;
        long long leftAvg = leftSum / height;
        long long rightAvg = rightSum / height;

        long long topDiff = (topAvg >= target) ? (topAvg - target) : ((long long)target - topAvg);
        long long bottomDiff = (bottomAvg >= target) ? (bottomAvg - target) : ((long long)target - bottomAvg);
        long long leftDiff = (leftAvg >= target) ? (leftAvg - target) : ((long long)target - leftAvg);
        long long rightDiff = (rightAvg >= target) ? (rightAvg - target) : ((long long)target - rightAvg);

        int removeSide = 0;
        long long removeDiff = topDiff;

        if (bottomDiff > removeDiff) {
            removeDiff = bottomDiff;
            removeSide = 1;
        }
        if (leftDiff > removeDiff) {
            removeDiff = leftDiff;
            removeSide = 2;
        }
        if (rightDiff > removeDiff) {
            removeSide = 3;
        }

        if (removeSide == 0) {
            ++top;
        } else if (removeSide == 1) {
            --bottom;
        } else if (removeSide == 2) {
            ++left;
        } else {
            --right;
        }
    }
}
