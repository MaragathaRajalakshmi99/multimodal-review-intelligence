# Annotation Guidelines

Category: Cell Phones & Accessories (cases, chargers, cables, screen
protectors, earphones, phones).

## Text labels
- **sentiment**: overall opinion. Mixed reviews -> the dominant feeling.
  Use the TEXT, not the star rating.
- **aspects**: every product characteristic clearly discussed, each with
  its own sentiment. Use [] if none. Choose from: battery, charging,
  display, camera, build_quality, durability (breaks/wears over time),
  design (looks/colour), fit (fits the phone or not), sound, connectivity
  (bluetooth/signal), ease_of_use, packaging, delivery, price_value,
  customer_service, other.
- **intent**:
  - praise = recommends / is happy.
  - complaint = reports a problem, no explicit request.
  - inquiry = asks a question.
  - refund_request = wants or got money back / returned it.
  - replacement_request = wants or got a new unit.
  - warranty_service = contacted seller/brand for repair or warranty.
  - other = none of the above.
- **emotion**: satisfaction (calm happy), excitement (very enthusiastic),
  neutral, confusion, disappointment (expected more, sad),
  frustration (annoyed by repeated trouble), anger (strong, hostile).
- **severity** of the problem described:
  - none = no problem.
  - low = cosmetic or minor annoyance, product still usable.
  - medium = feature partly fails, product hard to use.
  - high = product unusable, broken, unsafe (overheating, sharp glass,
    damaged the phone).
- **confidence**: your certainty from 0.0 to 1.0.

## Image labels (customer photo, optionally with catalog photo)
- **image_relevant**: false if the photo does not show the product
  (e.g. a random screenshot, a pet, blank image).
- **defect_visible**: true only if a defect is clearly VISIBLE.
- **defect_type**: none, scratch, crack, broken_part, discoloration,
  peeling_bubbling (screen protector bubbles/peeling), deformation
  (bent/warped/melted), packaging_damage, wrong_item, other.
- **text_image_consistency**: supports = photo shows what the text
  claims; contradicts = photo shows the opposite (text says broken,
  photo shows perfect item); unrelated = photo neither proves nor
  disproves the text.
- **catalog_match**: compare the received product with the catalog
  photo: matches / differs (colour, shape or parts differ) / unclear.
