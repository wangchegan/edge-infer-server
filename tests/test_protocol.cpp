#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "edge_infer/buffer_pool.hpp"
#include "edge_infer/protocol.hpp"
#include "test_framework.hpp"

namespace {

using namespace edge_infer;

InferRequest MakeSampleRequest(uint32_t seq_id, int32_t w, int32_t h) {
  InferRequest req;
  req.seq_id = seq_id;
  req.width = w;
  req.height = h;
  req.channels = 3;
  req.format = PixelFormat::kBgr888;
  const size_t total =
      static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(req.channels);
  req.owned_payload.resize(total);
  for (size_t i = 0; i < total; ++i) {
    req.owned_payload[i] = static_cast<uint8_t>((i * 37U + seq_id) & 0xFFU);
  }
  return req;
}

InferResult MakeSampleResult(uint32_t seq_id) {
  InferResult res;
  res.seq_id = seq_id;
  res.status = StatusCode::kOk;
  res.error_msg = "";
  res.preproc_ms = 1.25;
  res.infer_ms = 4.50;
  res.postproc_ms = 0.75;
  res.total_ms = 6.50;

  Detection d0;
  d0.x1 = 10.5f;
  d0.y1 = 20.25f;
  d0.x2 = 110.5f;
  d0.y2 = 220.75f;
  d0.score = 0.92f;
  d0.class_id = 0;
  d0.keypoints = {
      Keypoint{15.0f, 25.0f, 0.95f},
      Keypoint{30.5f, 40.5f, 0.88f},
      Keypoint{50.0f, 60.0f, 0.42f},
  };

  Detection d1;
  d1.x1 = 200.0f;
  d1.y1 = 150.0f;
  d1.x2 = 350.0f;
  d1.y2 = 400.0f;
  d1.score = 0.77f;
  d1.class_id = 2;

  res.detections.push_back(d0);
  res.detections.push_back(d1);
  return res;
}

}  // namespace

TEST(ProtocolTest, Crc32KnownTestVector) {
  const char* vec = "123456789";
  const uint32_t crc =
      ComputeCrc32(reinterpret_cast<const uint8_t*>(vec), std::strlen(vec));
  EXPECT_EQ(crc, 0xCBF43926U);

  const uint32_t empty_crc = ComputeCrc32(nullptr, 0U);
  EXPECT_EQ(empty_crc, 0x00000000U);
}

TEST(ProtocolTest, SingleFrameRoundTripPingPongRequestResponse) {
  FrameDecoder decoder;
  std::vector<Frame> frames;

  // 1. Ping / Pong round-trip
  {
    const std::vector<uint8_t> ping_payload = {'p', 'i', 'n', 'g'};
    auto raw_ping = EncodeFrame(MsgType::kPing, 10U, ping_payload);
    ASSERT_EQ(decoder.Feed(raw_ping.data(), raw_ping.size(), frames), 1U);
    ASSERT_EQ(frames.size(), 1U);
    EXPECT_EQ(frames[0].type, MsgType::kPing);
    EXPECT_EQ(frames[0].seq_id, 10U);
    EXPECT_EQ(frames[0].body, ping_payload);

    frames.clear();
    auto raw_pong = EncodeFrame(MsgType::kPong, 10U, nullptr, 0U);
    ASSERT_EQ(decoder.Feed(raw_pong.data(), raw_pong.size(), frames), 1U);
    ASSERT_EQ(frames.size(), 1U);
    EXPECT_EQ(frames[0].type, MsgType::kPong);
    EXPECT_EQ(frames[0].seq_id, 10U);
    EXPECT_TRUE(frames[0].body.empty());
  }

  // 2. InferRequest round-trip (owned payload + pooled payload)
  {
    frames.clear();
    const InferRequest req = MakeSampleRequest(42U, 16, 12);
    auto body = EncodeInferRequestBody(req);
    auto wire = EncodeFrame(MsgType::kInferRequest, 42U, body);

    ASSERT_EQ(decoder.Feed(wire.data(), wire.size(), frames), 1U);
    ASSERT_EQ(frames.size(), 1U);
    EXPECT_EQ(frames[0].type, MsgType::kInferRequest);
    EXPECT_EQ(frames[0].seq_id, 42U);

    InferRequest decoded;
    ASSERT_TRUE(DecodeInferRequestBody(frames[0].body.data(),
                                       frames[0].body.size(), frames[0].seq_id,
                                       &decoded));
    EXPECT_EQ(decoded.seq_id, req.seq_id);
    EXPECT_EQ(decoded.width, req.width);
    EXPECT_EQ(decoded.height, req.height);
    EXPECT_EQ(decoded.channels, req.channels);
    EXPECT_EQ(decoded.format, req.format);
    ASSERT_EQ(decoded.payload_size(), req.payload_size());
    EXPECT_EQ(std::memcmp(decoded.payload_data(), req.payload_data(),
                          req.payload_size()),
              0);

    // Also verify encoding from a PooledBufferPtr works identically.
    auto pool = BufferPool::Create(2U, 1024U);
    InferRequest pooled_req = req;
    pooled_req.owned_payload.clear();
    pooled_req.pooled_payload = pool->Acquire(req.payload_size());
    std::memcpy(pooled_req.pooled_payload->data, req.payload_data(),
                req.payload_size());
    auto pooled_body = EncodeInferRequestBody(pooled_req);
    EXPECT_EQ(pooled_body, body);
  }

  // 3. InferResponse with Detections & Keypoints round-trip
  {
    frames.clear();
    const InferResult res = MakeSampleResult(77U);
    auto body = EncodeInferResponseBody(res);
    auto wire = EncodeFrame(MsgType::kInferResponse, 77U, body);

    ASSERT_EQ(decoder.Feed(wire.data(), wire.size(), frames), 1U);
    ASSERT_EQ(frames.size(), 1U);
    EXPECT_EQ(frames[0].type, MsgType::kInferResponse);
    EXPECT_EQ(frames[0].seq_id, 77U);

    InferResult decoded;
    ASSERT_TRUE(DecodeInferResponseBody(frames[0].body.data(),
                                        frames[0].body.size(), &decoded));
    EXPECT_EQ(decoded.seq_id, res.seq_id);
    EXPECT_EQ(decoded.status, StatusCode::kOk);
    EXPECT_NEAR(decoded.preproc_ms, res.preproc_ms, 1e-3);
    EXPECT_NEAR(decoded.infer_ms, res.infer_ms, 1e-3);
    EXPECT_NEAR(decoded.postproc_ms, res.postproc_ms, 1e-3);
    EXPECT_NEAR(decoded.total_ms, res.total_ms, 1e-3);

    ASSERT_EQ(decoded.detections.size(), 2U);
    const auto& d0 = decoded.detections[0];
    EXPECT_NEAR(d0.x1, 10.5f, 1e-4f);
    EXPECT_NEAR(d0.y1, 20.25f, 1e-4f);
    EXPECT_NEAR(d0.x2, 110.5f, 1e-4f);
    EXPECT_NEAR(d0.y2, 220.75f, 1e-4f);
    EXPECT_NEAR(d0.score, 0.92f, 1e-4f);
    EXPECT_EQ(d0.class_id, 0);
    ASSERT_EQ(d0.keypoints.size(), 3U);
    EXPECT_NEAR(d0.keypoints[0].x, 15.0f, 1e-4f);
    EXPECT_NEAR(d0.keypoints[0].y, 25.0f, 1e-4f);
    EXPECT_NEAR(d0.keypoints[0].score, 0.95f, 1e-4f);
    EXPECT_NEAR(d0.keypoints[2].x, 50.0f, 1e-4f);
    EXPECT_NEAR(d0.keypoints[2].y, 60.0f, 1e-4f);
    EXPECT_NEAR(d0.keypoints[2].score, 0.42f, 1e-4f);

    const auto& d1 = decoded.detections[1];
    EXPECT_NEAR(d1.x1, 200.0f, 1e-4f);
    EXPECT_NEAR(d1.y1, 150.0f, 1e-4f);
    EXPECT_NEAR(d1.x2, 350.0f, 1e-4f);
    EXPECT_NEAR(d1.y2, 400.0f, 1e-4f);
    EXPECT_NEAR(d1.score, 0.77f, 1e-4f);
    EXPECT_EQ(d1.class_id, 2);
    EXPECT_TRUE(d1.keypoints.empty());
  }

  // 4. Error InferResponse round-trip
  {
    frames.clear();
    InferResult err_res;
    err_res.seq_id = 88U;
    err_res.status = StatusCode::kBackendError;
    err_res.error_msg = "simulated_backend_failure";
    auto body = EncodeInferResponseBody(err_res);
    auto wire = EncodeFrame(MsgType::kInferResponse, 88U, body);

    ASSERT_EQ(decoder.Feed(wire.data(), wire.size(), frames), 1U);
    InferResult decoded;
    ASSERT_TRUE(DecodeInferResponseBody(frames[0].body.data(),
                                        frames[0].body.size(), &decoded));
    EXPECT_EQ(decoded.seq_id, 88U);
    EXPECT_EQ(decoded.status, StatusCode::kBackendError);
    EXPECT_EQ(decoded.error_msg, "simulated_backend_failure");
  }

  EXPECT_EQ(decoder.buffered_bytes(), 0U);
  EXPECT_EQ(decoder.crc_errors(), 0U);
  EXPECT_EQ(decoder.oversize_errors(), 0U);
  EXPECT_EQ(decoder.version_errors(), 0U);
}

TEST(ProtocolTest, CoalescedMultiFrameDecoding) {
  std::vector<std::vector<uint8_t>> raw_frames;
  raw_frames.push_back(EncodeFrame(MsgType::kPing, 1U, {'a'}));
  raw_frames.push_back(EncodeFrame(MsgType::kPong, 2U, {'b', 'c'}));
  raw_frames.push_back(EncodeFrame(MsgType::kInferRequest, 3U,
                                   EncodeInferRequestBody(MakeSampleRequest(3U, 8, 8))));
  raw_frames.push_back(EncodeFrame(MsgType::kInferResponse, 4U,
                                   EncodeInferResponseBody(MakeSampleResult(4U))));
  raw_frames.push_back(EncodeFrame(MsgType::kError, 5U, {'e', 'r', 'r'}));

  std::vector<uint8_t> coalesced;
  for (const auto& f : raw_frames) {
    coalesced.insert(coalesced.end(), f.begin(), f.end());
  }

  FrameDecoder decoder;
  std::vector<Frame> decoded;
  const size_t n = decoder.Feed(coalesced.data(), coalesced.size(), decoded);
  ASSERT_EQ(n, 5U);
  ASSERT_EQ(decoded.size(), 5U);
  EXPECT_EQ(decoded[0].type, MsgType::kPing);
  EXPECT_EQ(decoded[0].seq_id, 1U);
  EXPECT_EQ(decoded[1].type, MsgType::kPong);
  EXPECT_EQ(decoded[1].seq_id, 2U);
  EXPECT_EQ(decoded[2].type, MsgType::kInferRequest);
  EXPECT_EQ(decoded[2].seq_id, 3U);
  EXPECT_EQ(decoded[3].type, MsgType::kInferResponse);
  EXPECT_EQ(decoded[3].seq_id, 4U);
  EXPECT_EQ(decoded[4].type, MsgType::kError);
  EXPECT_EQ(decoded[4].seq_id, 5U);
  EXPECT_EQ(decoder.buffered_bytes(), 0U);
}

TEST(ProtocolTest, OneByteAtATimeFragmentation) {
  auto f1 = EncodeFrame(MsgType::kPing, 101U, {'x', 'y', 'z'});
  auto f2 = EncodeFrame(MsgType::kInferRequest, 102U,
                        EncodeInferRequestBody(MakeSampleRequest(102U, 10, 6)));
  auto f3 = EncodeFrame(MsgType::kInferResponse, 103U,
                        EncodeInferResponseBody(MakeSampleResult(103U)));

  std::vector<uint8_t> stream;
  stream.insert(stream.end(), f1.begin(), f1.end());
  stream.insert(stream.end(), f2.begin(), f2.end());
  stream.insert(stream.end(), f3.begin(), f3.end());

  FrameDecoder decoder;
  std::vector<Frame> decoded;
  size_t total_returned = 0;
  for (size_t i = 0; i < stream.size(); ++i) {
    total_returned += decoder.Feed(&stream[i], 1U, decoded);
  }

  ASSERT_EQ(total_returned, 3U);
  ASSERT_EQ(decoded.size(), 3U);
  EXPECT_EQ(decoded[0].seq_id, 101U);
  EXPECT_EQ(decoded[1].seq_id, 102U);
  EXPECT_EQ(decoded[2].seq_id, 103U);
  EXPECT_EQ(decoder.buffered_bytes(), 0U);
  EXPECT_EQ(decoder.crc_errors(), 0U);
  EXPECT_EQ(decoder.resync_count(), 0U);

  InferRequest req;
  ASSERT_TRUE(DecodeInferRequestBody(decoded[1].body.data(),
                                     decoded[1].body.size(), decoded[1].seq_id,
                                     &req));
  EXPECT_EQ(req.width, 10);
  EXPECT_EQ(req.height, 6);

  InferResult res;
  ASSERT_TRUE(DecodeInferResponseBody(decoded[2].body.data(),
                                      decoded[2].body.size(), &res));
  EXPECT_EQ(res.detections.size(), 2U);
}

TEST(ProtocolTest, CorruptedCrcDetectionAndStreamRecovery) {
  // Choose payload bytes free of magic bytes (0x45 / 0x49) for clean recovery.
  const std::vector<uint8_t> bad_payload = {'a', 'b', 'c', 'd', 'f', 'g', 'h'};
  auto bad_frame = EncodeFrame(MsgType::kPing, 200U, bad_payload);
  // Corrupt the CRC trailer byte.
  bad_frame.back() ^= 0xFFU;

  const std::vector<uint8_t> good_payload = {'o', 'k', '!', '!'};
  auto good_frame = EncodeFrame(MsgType::kPong, 201U, good_payload);

  std::vector<uint8_t> stream;
  stream.insert(stream.end(), bad_frame.begin(), bad_frame.end());
  stream.insert(stream.end(), good_frame.begin(), good_frame.end());

  FrameDecoder decoder;
  std::vector<Frame> decoded;
  const size_t n = decoder.Feed(stream.data(), stream.size(), decoded);

  EXPECT_GE(decoder.crc_errors(), 1U);
  ASSERT_EQ(n, 1U);
  ASSERT_EQ(decoded.size(), 1U);
  EXPECT_EQ(decoded[0].type, MsgType::kPong);
  EXPECT_EQ(decoded[0].seq_id, 201U);
  EXPECT_EQ(decoded[0].body, good_payload);
}

TEST(ProtocolTest, GarbagePrefixResynchronization) {
  const std::vector<uint8_t> garbage = {0xAA, 0xBB, 0xCC, 0xDD, 0x00, 0x11,
                                        0x22, 0x33, 0xFF, 0xFE, 0x01, 0x02};
  const std::vector<uint8_t> payload = {'s', 'y', 'n', 'c'};
  auto valid = EncodeFrame(MsgType::kPing, 300U, payload);

  std::vector<uint8_t> stream = garbage;
  stream.insert(stream.end(), valid.begin(), valid.end());

  FrameDecoder decoder;
  std::vector<Frame> decoded;
  const size_t n = decoder.Feed(stream.data(), stream.size(), decoded);

  EXPECT_GT(decoder.resync_count(), 0U);
  ASSERT_EQ(n, 1U);
  ASSERT_EQ(decoded.size(), 1U);
  EXPECT_EQ(decoded[0].type, MsgType::kPing);
  EXPECT_EQ(decoded[0].seq_id, 300U);
  EXPECT_EQ(decoded[0].body, payload);
  EXPECT_EQ(decoder.buffered_bytes(), 0U);
}

TEST(ProtocolTest, OversizeBodyLengthRejectionNoOom) {
  // Forge a header claiming a huge body_len (2 GiB - 1) without sending body bytes.
  auto forged = EncodeFrame(MsgType::kInferRequest, 400U, nullptr, 0U);
  const uint32_t huge_len = 0x7FFFFFFFU;
  forged[8] = static_cast<uint8_t>(huge_len & 0xFFU);
  forged[9] = static_cast<uint8_t>((huge_len >> 8) & 0xFFU);
  forged[10] = static_cast<uint8_t>((huge_len >> 16) & 0xFFU);
  forged[11] = static_cast<uint8_t>((huge_len >> 24) & 0xFFU);
  forged[12] = 0U;
  forged[13] = 0U;
  forged[14] = 0U;
  forged[15] = 0U;

  auto good_after = EncodeFrame(MsgType::kPong, 401U, {'o', 'k'});
  std::vector<uint8_t> stream;
  stream.insert(stream.end(), forged.begin(), forged.end());
  stream.insert(stream.end(), good_after.begin(), good_after.end());

  FrameDecoder decoder(1024U);
  std::vector<Frame> decoded;
  decoder.Feed(stream.data(), stream.size(), decoded);

  EXPECT_GT(decoder.oversize_errors(), 0U);
  ASSERT_EQ(decoded.size(), 1U);
  EXPECT_EQ(decoded[0].type, MsgType::kPong);
  EXPECT_EQ(decoded[0].seq_id, 401U);
}

TEST(ProtocolTest, UnsupportedProtocolVersionRejection) {
  auto bad_ver = EncodeFrame(MsgType::kPing, 500U, nullptr, 0U);
  // Byte [2] is protocol version.
  bad_ver[2] = static_cast<uint8_t>(kProtoVersion + 5U);
  bad_ver[12] = 0U;
  bad_ver[13] = 0U;
  bad_ver[14] = 0U;
  bad_ver[15] = 0U;

  auto good_after = EncodeFrame(MsgType::kPing, 501U, {'v', '1'});
  std::vector<uint8_t> stream;
  stream.insert(stream.end(), bad_ver.begin(), bad_ver.end());
  stream.insert(stream.end(), good_after.begin(), good_after.end());

  FrameDecoder decoder;
  std::vector<Frame> decoded;
  decoder.Feed(stream.data(), stream.size(), decoded);

  EXPECT_GT(decoder.version_errors(), 0U);
  ASSERT_EQ(decoded.size(), 1U);
  EXPECT_EQ(decoded[0].type, MsgType::kPing);
  EXPECT_EQ(decoded[0].seq_id, 501U);
}

TEST(ProtocolTest, ShmInferDescriptorRoundTripAndValidation) {
  // 1. Valid BGR888 descriptor round-trip through wire frame
  {
    ShmInferDescriptor desc;
    desc.slot_id = 7U;
    desc.width = 640;
    desc.height = 480;
    desc.channels = 3;
    desc.format = PixelFormat::kBgr888;
    desc.data_bytes = 640U * 480U * 3U;
    desc.generation = 0x123456789ABCDEF1ULL;

    const auto body = EncodeShmInferRequestBody(desc);
    ASSERT_EQ(body.size(), 29U);

    const auto wire = EncodeFrame(MsgType::kShmInferRequest, 99U, body);
    ASSERT_EQ(wire.size(), kFrameHeaderSize + 29U + kFrameTrailerSize);

    FrameDecoder decoder;
    std::vector<Frame> frames;
    ASSERT_EQ(decoder.Feed(wire.data(), wire.size(), frames), 1U);
    ASSERT_EQ(frames.size(), 1U);
    EXPECT_EQ(frames[0].type, MsgType::kShmInferRequest);
    EXPECT_EQ(frames[0].seq_id, 99U);

    ShmInferDescriptor decoded{};
    ASSERT_TRUE(DecodeShmInferRequestBody(frames[0].body.data(),
                                          frames[0].body.size(), &decoded));
    EXPECT_EQ(decoded.slot_id, desc.slot_id);
    EXPECT_EQ(decoded.width, desc.width);
    EXPECT_EQ(decoded.height, desc.height);
    EXPECT_EQ(decoded.channels, desc.channels);
    EXPECT_EQ(decoded.format, desc.format);
    EXPECT_EQ(decoded.data_bytes, desc.data_bytes);
    EXPECT_EQ(decoded.generation, desc.generation);
  }

  // 2. Valid RawNchwFp32 descriptor round-trip
  {
    ShmInferDescriptor desc;
    desc.slot_id = 0U;
    desc.width = 64;
    desc.height = 64;
    desc.channels = 3;
    desc.format = PixelFormat::kRawNchwFp32;
    desc.data_bytes = 64U * 64U * 3U * sizeof(float);
    desc.generation = 42ULL;

    const auto body = EncodeShmInferRequestBody(desc);
    ASSERT_EQ(body.size(), 29U);
    ShmInferDescriptor decoded{};
    ASSERT_TRUE(DecodeShmInferRequestBody(body.data(), body.size(), &decoded));
    EXPECT_EQ(decoded.slot_id, 0U);
    EXPECT_EQ(decoded.format, PixelFormat::kRawNchwFp32);
    EXPECT_EQ(decoded.data_bytes, desc.data_bytes);
    EXPECT_EQ(decoded.generation, 42ULL);
  }

  // 3. Validation failures
  {
    ShmInferDescriptor base;
    base.slot_id = 1U;
    base.width = 32;
    base.height = 32;
    base.channels = 3;
    base.format = PixelFormat::kBgr888;
    base.data_bytes = 32U * 32U * 3U;
    base.generation = 1ULL;

    const auto valid_body = EncodeShmInferRequestBody(base);
    ShmInferDescriptor out{};

    // Null pointers & wrong lengths
    EXPECT_FALSE(DecodeShmInferRequestBody(nullptr, 29U, &out));
    EXPECT_FALSE(DecodeShmInferRequestBody(valid_body.data(), 29U, nullptr));
    EXPECT_FALSE(DecodeShmInferRequestBody(valid_body.data(), 28U, &out));
    std::vector<uint8_t> too_long = valid_body;
    too_long.push_back(0U);
    EXPECT_FALSE(
        DecodeShmInferRequestBody(too_long.data(), too_long.size(), &out));

    // Invalid width / height / channels
    auto check_invalid = [&](ShmInferDescriptor bad) {
      const auto b = EncodeShmInferRequestBody(bad);
      EXPECT_FALSE(DecodeShmInferRequestBody(b.data(), b.size(), &out));
    };

    ShmInferDescriptor bad = base;
    bad.width = 0;
    check_invalid(bad);

    bad = base;
    bad.width = -4;
    check_invalid(bad);

    bad = base;
    bad.width = 65537;
    check_invalid(bad);

    bad = base;
    bad.height = 0;
    check_invalid(bad);

    bad = base;
    bad.channels = 0;
    check_invalid(bad);

    bad = base;
    bad.channels = 17;
    check_invalid(bad);

    // Invalid format byte (offset 16)
    std::vector<uint8_t> bad_fmt = valid_body;
    bad_fmt[16] = 3U;
    EXPECT_FALSE(DecodeShmInferRequestBody(bad_fmt.data(), bad_fmt.size(), &out));

    // Invalid data_bytes (0 and > kMaxFrameBodySize)
    bad = base;
    bad.data_bytes = 0U;
    check_invalid(bad);

    bad = base;
    bad.data_bytes = static_cast<uint32_t>(kMaxFrameBodySize + 1U);
    check_invalid(bad);
  }
}
