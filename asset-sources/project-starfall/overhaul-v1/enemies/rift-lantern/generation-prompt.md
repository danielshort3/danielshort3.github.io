# Rift Lantern illustration brief

Draw a lantern moth with an amber abdomen, a dark mask, leafy feelers and cream wings with turquoise eyespots. Hinge both pairs of wings at the thorax. The upper pair leads the stroke. Fold the lower scallops during the downstroke, then open the wings again. Keep the face stable as the body floats.

The engine fixes aim at the beginning of a 520 ms windup. Draw the wings together and brighten the core before release. The light bolt is a separate projectile and only damages on collision. Relax the wings on recovery. Track the mask and eyes.

Use Starfall’s illustrated finish, upper-left light, dark contours and clear facial features. Follow the Oracle and Glowcap studies for legibility and deliberate poses. Keep the actor facing right. Segmented coral danger cues (`#F06A60`), hit bursts and any projectiles belong to the combat renderer. Leave the sprite free of effects and respect the engine’s cancellation and recovery events.

The editable master is `build/illustrate-project-starfall-verge.js`. Draw six poses per row for idle, movement, telegraph, attack, projectile, buff, hit and defeat in that order. Use genuine transparent gutters, one shared scale and a fixed hover pivot at (80, 80) in each packed 160 × 160 cell. The source configuration records each corresponding two-times source anchor. Use the standard enemy importer to produce the portrait and 960 × 1280 sheet.
