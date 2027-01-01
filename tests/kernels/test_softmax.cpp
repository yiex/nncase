/* Copyright 2019-2021 Canaan Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "kernel_test.h"
#include <cmath>
#include <gtest/gtest.h>
#include <iostream>
#include <nncase/kernels/stackvm/tensor_ops.h>
#include <nncase/runtime/datatypes.h>
#include <nncase/runtime/half.h>
#include <nncase/runtime/runtime_tensor.h>
#include <nncase/runtime/simple_types.h>
#include <nncase/runtime/stackvm/opcode.h>
#include <ortki/operators.h>

using namespace nncase;
using namespace nncase::runtime;
using namespace ortki;

#define TEST_CASE_NAME "test_softmax"

class SoftmaxTest : public KernelTest,
                    public ::testing::TestWithParam<std::tuple<int>> {
  public:
    void SetUp() override {
        READY_SUBCASE()

        auto l_shape = GetShapeArray("lhs_shape");
        auto value = GetNumber("axis");
        auto typecode = GetDataType("lhs_type");

        input =
            hrt::create(typecode, l_shape, host_runtime_tensor::pool_cpu_only)
                .expect("create tensor failed");
        init_tensor(input);
        axis_value = value >= (long)l_shape.size() ? 0 : value;
        axis_value = axis_value < -(long)l_shape.size() ? 0 : axis_value;
        int64_t axis_ptr[] = {axis_value};
        axis = hrt::create(
                   dt_int64, {1},
                   {reinterpret_cast<gsl::byte *>(axis_ptr), sizeof(axis_ptr)},
                   true, host_runtime_tensor::pool_cpu_only)
                   .expect("create tensor failed");
    }

    void TearDown() override { CLEAR_SUBCASE() }

  protected:
    runtime_tensor input;
    runtime_tensor axis;
    int64_t axis_value;
};

INSTANTIATE_TEST_SUITE_P(Softmax, SoftmaxTest,
                         testing::Combine(testing::Range(0, MAX_CASE_NUM)));

TEST_P(SoftmaxTest, Softmax) {
    auto l_ort = runtime_tensor_2_ort_tensor(input);

    // expected
    auto output_ort = ortki_Softmax(l_ort, axis_value);
    size_t size = 0;
    void *ptr_ort = tensor_buffer(output_ort, &size);
    dims_t shape(tensor_rank(output_ort));
    tensor_shape(output_ort, reinterpret_cast<int64_t *>(shape.data()));
    auto expected = hrt::create(input.datatype(), shape,
                                {reinterpret_cast<gsl::byte *>(ptr_ort), size},
                                true, host_runtime_tensor::pool_cpu_only)
                        .expect("create tensor failed");

    // actual
    auto output = kernels::stackvm::softmax(input.impl(), axis.impl())
                      .expect("softmax failed");
    runtime_tensor actual(output.as<tensor>().expect("as tensor failed"));

    bool result = is_same_tensor(expected, actual) ||
                  cosine_similarity_tensor(expected, actual);

    if (!result) {
        std::cout << "actual ";
        print_runtime_tensor(actual);
        std::cout << "expected ";
        print_runtime_tensor(expected);
    }

    // compare
    EXPECT_TRUE(result);
}

#if defined(__riscv_vector)
TEST(Softmax, NormalizesSkewedHalfRows) {
    // At VLEN=128 each row spans one full e16m8 vector and a tail.
    constexpr size_t cols = 96;
    nncase::half values[2 * cols];
    for (auto &v : values)
        v = nncase::half(-8.0f);
    values[0] = values[2 * cols - 1] = nncase::half(0.0f);

    auto input = hrt::create(dt_float16, {2, cols},
                             gsl::as_writable_bytes(gsl::make_span(values)),
                             true, hrt::pool_cpu_only)
                     .unwrap_or_throw();
    int64_t last[] = {-1};
    auto axis =
        hrt::create(dt_int64, {1}, gsl::as_writable_bytes(gsl::make_span(last)),
                    true, hrt::pool_cpu_only)
            .unwrap_or_throw();
    auto output = hrt::create(dt_float16, {2, cols}, hrt::pool_cpu_only)
                      .unwrap_or_throw();
    kernels::stackvm::softmax(input.impl(), axis.impl(), output.impl())
        .unwrap_or_throw();

    auto map = hrt::map(output, map_read).unwrap_or_throw();
    auto data = map.buffer().as_span<nncase::half>();
    ASSERT_EQ(data.size(), 2 * cols);
    const double peak = 1.0 / (1.0 + (cols - 1) * std::exp(-8.0));
    for (size_t row = 0; row < 2; ++row) {
        double sum = 0;
        for (size_t col = 0; col < cols; ++col)
            sum += static_cast<float>(data[row * cols + col]);
        EXPECT_NEAR(sum, 1.0, 0.002);
        const auto index = row == 0 ? 0 : 2 * cols - 1;
        EXPECT_NEAR(static_cast<float>(data[index]), peak, 0.002);
    }
}
#endif

int main(int argc, char *argv[]) {
    READY_TEST_CASE_GENERATE()
    FOR_LOOP(lhs_shape, i)
    FOR_LOOP(axis, j)
    FOR_LOOP(lhs_type, k)
    SPLIT_ELEMENT(lhs_shape, i)
    SPLIT_ELEMENT(axis, j)
    SPLIT_ELEMENT(lhs_type, k)
    WRITE_SUB_CASE()
    FOR_LOOP_END()
    FOR_LOOP_END()
    FOR_LOOP_END()

    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}