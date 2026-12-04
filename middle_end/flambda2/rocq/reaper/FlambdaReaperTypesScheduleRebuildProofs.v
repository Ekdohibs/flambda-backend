(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The proofs of FlambdaReaperTypesScheduleRebuildSpec.v. Nothing here
   needs review.

   The sections on subkinds of FlambdaReaperTypesProofs.v
   ([Subkinds_sound], [Subkinds_rebuilt], [Subkinds_rel]) and
   [subkinds_of_context_sound_all] read of their least solution only that
   it is closed ([subkinds_closed]); they are repeated here, their proofs
   as they are, with tables closed under the rules in place of a least
   solution, under the same names (in this module). The statements of the
   reaper with types are then proved as those of
   FlambdaReaperTypesProofs.v, closedness read off [check_closed], which
   they take, and the rewriting of subkinds off [schedule_solution]. *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList OxCamlOption.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaPrimitiveSpec
  FlambdaPrimitiveProofs FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperRebuild
  FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesProofs FlambdaReaperScheduleSpec
  FlambdaReaperTypesScheduleRebuildSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeGrammarProofs FlambdaTypeMeaningSpec FlambdaTypeMeaningProofs
  FlambdaBindingTime FlambdaTypingEnv FlambdaTypingEnvSpec
  FlambdaTypingEnvProofs FlambdaExpandHead FlambdaExpandHeadSpec
  FlambdaExpandHeadProofs FlambdaTypeAccessSpec FlambdaProvers
  FlambdaTypeMeaningBoolSpec FlambdaTypeMeaningBoolProofs
  FlambdaEnvAliases FlambdaEnvAliasesSpec FlambdaEnvAliasesProofs.
From OxCamlFlambda2 Require FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSimProofs FlambdaSubkindProofs
  FlambdaSemanticsProofs FlambdaReaperFlowProofs FlambdaReaperRebuildProofs
  FlambdaReaperCallingConventionsProofs
  FlambdaReaperUnboxingRefinesHeapProofs
  FlambdaReaperUnboxingRefinesCallsProofs
  FlambdaReaperUnboxingRefinesClosuresProofs
  FlambdaReaperUnboxingRefinesReachProofs
  FlambdaReaperUnboxingRefinesReach2Proofs
  FlambdaReaperUnboxingRefinesOver2Proofs
  FlambdaReaperUnboxingRefinesReach3Proofs FlambdaReaperLocalFieldsProofs
  FlambdaReaperUnboxingRefinesUnitFlowProofs.
Import ListNotations.

(* ======================================================================== *)
(* What is stated of a parameter holds, for closed tables                   *)
(* ======================================================================== *)

(* The proof is for any relation [R] of the values of the two runs and
   static environments that have of the values what the statement reads:
   [rebuilt_value] and [statics_rebuilt], and the relation of the
   simulation of the rebuild (FlambdaReaperRebuildProofs.rel and
   [statics_rel]), with which the rebuild with types is shown to refine
   the unit. *)
Section Subkinds_sound.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Variable sets : list set_of_closures.
Variables statics statics' : static_env.

Hypothesis Hc :
  closed is_local (graph_of_facts F) (solution_of_tables T).
Hypothesis Hlocal : is_local_slots_only is_local.

Local Abbreviation G := (graph_of_facts F).
Local Abbreviation sol := (solution_of_tables T).
Local Abbreviation ctx := (plain_context is_local F T sets).

Variable R : value -> node -> value -> Prop.

(* The field [i] of a block of values whose allocation is [a]. *)
Definition field_R (a : node) (i : nat) (field field' : value) : Prop :=
  kind_of_value field = Value ->
  ∃ from : node,
    g_constructor G a (Field_block i Value) from
    ∧ (s_field_used sol a (Field_block i Value) = true ->
       s_has_usage sol from = true ∧ R field from field')
    ∧ (s_field_used sol a (Field_block i Value) = false ->
       field' = Value_const (Poison Value)).

Hypothesis HR_kind :
  ∀ (v : value) (n : node) (v' : value),
    R v n v' -> kind_of_value v' = kind_of_value v.
Hypothesis HR_null :
  ∀ (v : value) (n : node) (v' : value),
    R v n v' -> v' = Value_const Null -> v = Value_const Null.
Hypothesis HR_const :
  ∀ (c : const) (n : node) (v' : value),
    R (Value_const c) n v' -> v' = Value_const c.
Hypothesis HR_poison :
  ∀ (v : value) (n : node) (v' : value) (k : flambda_kind),
    metadata_at sol Many_sources_any_usage n -> R v n v' ->
    v' = Value_const (Poison k) -> v = Value_const (Poison k).
Hypothesis HR_symbol :
  ∀ (s : symbol) (n : node) (v' : value),
    R (Value_symbol s) n v' ->
    v' = Value_symbol s ∧ may_come_from sol (Node_symbol s) n
    ∧ (s_has_usage sol n = true -> s_has_usage sol (Node_symbol s) = true).
Hypothesis HR_block :
  ∀ (tag : Z) (fields : list value) (n : node) (v' : value),
    R (Value_block tag fields) n v' ->
    ∃ (a : node) (fields' : list value),
      may_come_from sol a n ∧ s_has_source sol a = true
      ∧ v' = Value_block tag fields'
      ∧ fields_rebuilt (field_R a) 0 fields fields'.
Hypothesis HR_boxed :
  ∀ (c : const) (n : node) (v' : value),
    R (Value_boxed_number c) n v' ->
    ∃ (a : node) (bn : boxable_number) (from : node),
      may_come_from sol a n ∧ s_has_source sol a = true
      ∧ is_number_of_kind bn c = true
      ∧ g_constructor G a (Field_boxed_number bn) from
      ∧ v' = (if s_field_used sol a (Field_boxed_number bn)
              then Value_boxed_number c
              else Value_const (Poison Value)).
Hypothesis HS_sourced :
  ∀ (s : symbol) (allocated : statically_allocated_value),
    lookup s (static_values statics) = Some allocated ->
    s_has_source sol (Node_symbol s) = true.
Hypothesis HS_boxed :
  ∀ (s : symbol) (c : const),
    lookup s (static_values statics)
    = Some (Static_boxed_number (Value_const c)) ->
    s_has_usage sol (Node_symbol s) = true ->
    lookup s (static_values statics')
    = Some (Static_boxed_number (Value_const c)).
Hypothesis HS_block :
  ∀ (s : symbol) (tag : Z) (fields : list value),
    lookup s (static_values statics) = Some (Static_block tag fields) ->
    s_has_usage sol (Node_symbol s) = true ->
    ∃ fields' : list value,
      lookup s (static_values statics') = Some (Static_block tag fields')
      ∧ fields_rebuilt (field_R (Node_symbol s)) 0 fields fields'.

Lemma subkinds_closed : closed is_local G sol.
Proof. exact Hc. Qed.

Lemma block_not_local (i : nat) (k : flambda_kind) :
  is_local (Field_block i k) = false.
Proof.
  destruct (is_local (Field_block i k)) eqn:E; [ | reflexivity ].
  destruct (Hlocal _ E) as [(w & Hw) | (g & Hg)]; discriminate.
Qed.

Lemma boxed_not_local (bn : boxable_number) :
  is_local (Field_boxed_number bn) = false.
Proof.
  destruct (is_local (Field_boxed_number bn)) eqn:E; [ | reflexivity ].
  destruct (Hlocal _ E) as [(w & Hw) | (g & Hg)]; discriminate.
Qed.

(* What is kept at [Anything], under a metadata of any usage. *)
Lemma anything_sound (nb : bool) (v : value) (n : node) (v' : value) :
  metadata_at sol Many_sources_any_usage n -> R v n v' ->
  value_at statics (nb, Subkind_anything) v = true ->
  value_at statics' (nb, Subkind_anything) v' = true.
Proof.
  intros Hmd Hv Hat. destruct v' as [c' | | | | | | | | ]; try reflexivity.
  destruct c'; try reflexivity.
  - rewrite (HR_null v n _ Hv eq_refl) in Hat. exact Hat.
  - match goal with
    | |- value_at _ _ (Value_const (Poison ?k)) = true =>
      rewrite (HR_poison v n _ k Hmd Hv eq_refl) in Hat
    end.
    exact Hat.
Qed.

Lemma tagged_sound (nb : bool) (v : value) (n : node) (v' : value) :
  R v n v' ->
  value_at statics (nb, Subkind_tagged_immediate) v = true ->
  value_at statics' (nb, Subkind_tagged_immediate) v' = true.
Proof.
  intros Hv Hat. destruct v as [c | | | | | | | | ];
    try (cbn in Hat; discriminate Hat).
  rewrite (HR_const c n v' Hv). destruct c; exact Hat.
Qed.

(* What is erased. *)
Lemma erase_sound (nb : bool) (sk : subkind) (v : value) (n : node)
    (v' : value) :
  R v n v' -> value_at statics (nb, sk) v = true ->
  value_at statics' (erase_subkind (nb, sk)) v' = true.
Proof. intros _ _. apply FlambdaSubkindProofs.value_at_any_value. Qed.

Lemma rewrite_subkind_erasing (m : rewrite_metadata) (nb : bool)
    (sk : subkind) :
  erasing m = true ->
  rewrite_subkind ctx m nb sk = erase_subkind (nb, sk).
Proof. destruct m, sk; try discriminate; reflexivity. Qed.

Lemma rewrite_field_subkinds_any (sks : field_subkinds) :
  ∀ i : nat,
    rewrite_field_subkinds ctx Many_sources_any_usage i sks = sks.
Proof.
  induction sks as [ | nb sk rest IH]; intros i; [ reflexivity | ].
  cbn [rewrite_field_subkinds].
  change (follow_field ctx Many_sources_any_usage (Field_block i Value))
    with Many_sources_any_usage.
  rewrite IH. destruct sk; reflexivity.
Qed.

Lemma rewrite_shapes_any (shapes : constructor_shapes) :
  rewrite_shapes ctx Many_sources_any_usage shapes = shapes.
Proof.
  induction shapes as [ | tag rest IH | tag sks rest IH]; cbn [rewrite_shapes];
    [ reflexivity | rewrite IH; reflexivity | ].
  rewrite IH, rewrite_field_subkinds_any. reflexivity.
Qed.

(* Under a metadata that does not erase, [rewrite_subkind] at the head. *)
Definition head_rewrite (m : rewrite_metadata) (nb : bool) (sk : subkind)
    : param_subkind :=
  match sk with
  | Subkind_anything =>
    match m with
    | Many_sources_any_usage => (nb, sk)
    | No_source | At_least_one_source_no_usages | Single_source _
    | Many_sources_usages _ =>
      erase_subkind (nb, sk)
    end
  | Subkind_tagged_immediate => (nb, sk)
  | Subkind_boxed_number bn => rewrite_boxed_number_kind ctx m (nb, sk) bn
  | Subkind_variant consts shapes =>
    (nb, Subkind_variant consts (rewrite_shapes ctx m shapes))
  end.

Lemma rewrite_subkind_head (m : rewrite_metadata) (nb : bool)
    (sk : subkind) :
  erasing m = false -> rewrite_subkind ctx m nb sk = head_rewrite m nb sk.
Proof.
  intros Hm. destruct m; try discriminate Hm; destruct sk; try reflexivity.
  cbn [rewrite_subkind head_rewrite]. rewrite rewrite_shapes_any.
  reflexivity.
Qed.

(* The metadata of a field of a block whose allocation the metadata
   describes: [At_least_one_source_no_usages] where the allocation does not
   use it, and one that holds where the field is held otherwise. *)
Lemma field_metadata (m : rewrite_metadata) (a from : node) (f : field) :
  erasing m = false -> describes sol m a -> g_constructor G a f from ->
  is_local f = false ->
  (s_field_used sol a f = false ->
   follow_field ctx m f = At_least_one_source_no_usages)
  ∧ (s_field_used sol a f = true ->
     erasing (follow_field ctx m f) = true
     ∨ metadata_at sol (follow_field ctx m f) from).
Proof.
  intros Hm Hd Hcons Hloc.
  destruct (forgets m) eqn:Hf.
  - destruct m as [ | source | | [ | u us] | ]; try discriminate Hm;
      try discriminate Hf.
    split; intros _; [ reflexivity | left; reflexivity ].
  - split; intros Hfu.
    + exact (follow_field_unused ctx is_local subkinds_closed m a from f Hd
               Hf Hcons Hloc Hfu).
    + right.
      exact (follow_field_at ctx is_local subkinds_closed m a from f Hd Hf
               Hcons Hloc Hfu).
Qed.

Definition sk_sound (sk : subkind) : Prop :=
  ∀ (m : rewrite_metadata) (nb : bool) (v : value) (n : node) (v' : value),
    erasing m = false -> metadata_at sol m n -> s_has_usage sol n = true ->
    R v n v' -> value_at statics (nb, sk) v = true ->
    value_at statics' (rewrite_subkind ctx m nb sk) v' = true.

Definition shapes_sound (shapes : constructor_shapes) : Prop :=
  ∀ (m : rewrite_metadata) (a : node) (tag : Z) (fields fields' : list value),
    erasing m = false -> describes sol m a ->
    fields_rebuilt (field_R a) 0 fields fields' ->
    block_of_shapes statics shapes tag fields = true ->
    block_of_shapes statics' (rewrite_shapes ctx m shapes) tag
      fields'
    = true.

Definition field_subkinds_sound (sks : field_subkinds) : Prop :=
  ∀ (m : rewrite_metadata) (a : node) (i : nat)
    (fields fields' : list value),
    erasing m = false -> describes sol m a ->
    fields_rebuilt (field_R a) i fields fields' ->
    fields_of_subkinds statics sks fields = true ->
    fields_of_subkinds statics' (rewrite_field_subkinds ctx m i sks)
      fields'
    = true.

(* The allocation that a value at [n] comes from, described. *)
Lemma describes_at (m : rewrite_metadata) (a n : node) :
  metadata_at sol m n -> may_come_from sol a n -> s_has_source sol a = true ->
  describes sol m a.
Proof. intros Hmd Ha Hhs. exact (Hmd a Ha Hhs). Qed.

(* A name whose metadata is of its usages has a use. *)
Lemma metadata_usages_used (x : node) (us : list node) :
  metadata_for_name ctx x = Many_sources_usages us -> s_has_usage sol x = true.
Proof.
  unfold metadata_for_name. intros H.
  destruct (get_single_source ctx x);
    try (destruct (has_use ctx x); discriminate H).
  unfold get_usages in H.
  destruct (has_use ctx x) eqn:Hh; [ exact Hh | discriminate H ].
Qed.

Lemma boxed_number_contents (S : static_env) (nb : bool)
    (bn bn' : boxable_number) (c : const) :
  is_number_of_kind bn' c = true ->
  value_at S (nb, Subkind_boxed_number bn) (Value_boxed_number c) = true ->
  bn' = bn.
Proof.
  intros Hk Hat. pose proof (is_number_of_kind_boxable bn' c Hk) as Hb.
  unfold value_at in Hat. cbn [snd value_of_subkind boxed_number_of] in Hat.
  unfold boxable_contents in Hat.
  repeat (rewrite Hb in Hat; cbv beta iota in Hat).
  unfold boxable_number_eqb in Hat.
  destruct (boxable_number_eq_dec bn bn') as [-> | ]; [ reflexivity | ].
  discriminate Hat.
Qed.

Lemma subkinds_sound_all :
  (∀ sk : subkind, sk_sound sk)
  ∧ (∀ shapes : constructor_shapes, shapes_sound shapes)
  ∧ (∀ sks : field_subkinds, field_subkinds_sound sks).
Proof.
  apply subkind_comb.
  - (* Anything *)
    intros m nb v n v' Hm Hmd _ Hv Hat.
    rewrite rewrite_subkind_head by exact Hm. cbn [head_rewrite].
    destruct m; try apply FlambdaSubkindProofs.value_at_any_value.
    exact (anything_sound nb v n v' Hmd Hv Hat).
  - (* Tagged_immediate *)
    intros m nb v n v' Hm _ _ Hv Hat. rewrite rewrite_subkind_head by exact Hm.
    exact (tagged_sound nb v n v' Hv Hat).
  - (* A boxed number *)
    intros bn m nb v n v' Hm Hmd Hhu Hv Hat.
    rewrite rewrite_subkind_head by exact Hm. cbn [head_rewrite].
    unfold rewrite_boxed_number_kind.
    destruct (follow_field ctx m (Field_boxed_number bn)) eqn:Hff;
      try exact (erase_sound nb _ v n v' Hv Hat).
    all: destruct v as [c | | | s | tag fields | | c | | ];
      try (cbn in Hat; discriminate Hat).
    all: first
      [ (* A constant. *)
        solve
          [ rewrite (HR_const c n v' Hv);
            destruct c; try exact Hat; cbn in Hat; unfold says_nothing in Hat;
            rewrite andb_false_r in Hat; discriminate Hat ]
      | (* A symbol bound to a boxed number. *)
        solve
          [ destruct (HR_symbol _ _ _ Hv) as (-> & Hmay & Hsu);
            cbn [value_at fst snd value_of_subkind boxed_number_of] in Hat;
            cbn [value_at fst snd value_of_subkind
                 boxed_number_of];
            destruct (lookup s (static_values statics)) as [allocated | ]
              eqn:Hl; [ | discriminate Hat ];
            destruct allocated as [ | | | contents | | | ];
              try discriminate Hat;
            destruct contents as [c0 | | | | | | | | ]; try discriminate Hat;
            rewrite (HS_boxed s c0 Hl (Hsu Hhu)); exact Hat ]
      | (* A boxed number. *)
        solve
          [ destruct (HR_boxed _ _ _ Hv)
              as (a & bn' & from & Hmay & Hhs & Hk & Hcons & ->);
            rewrite (boxed_number_contents statics nb bn bn' c Hk Hat)
              in Hcons |- *;
            destruct (field_metadata m a from (Field_boxed_number bn) Hm
                        (Hmd a Hmay Hhs) Hcons (boxed_not_local bn))
              as [Hun _];
            destruct (s_field_used sol a (Field_boxed_number bn)) eqn:Hfu;
              [ exact Hat
              | rewrite (Hun eq_refl) in Hff; discriminate Hff ] ] ].
  - (* A variant *)
    intros consts shapes IH m nb v n v' Hm Hmd Hhu Hv Hat.
    rewrite rewrite_subkind_head by exact Hm. cbn [head_rewrite].
    destruct v as [c | | | s | tag fields | | c | | ];
      try (cbn in Hat; discriminate Hat).
    + rewrite (HR_const c n v' Hv).
      destruct c; try exact Hat; cbn in Hat; unfold says_nothing in Hat;
        rewrite andb_false_r in Hat; discriminate Hat.
    + destruct (HR_symbol _ _ _ Hv) as (-> & Hmay & Hsu).
      cbn [value_at fst snd value_of_subkind block_of] in Hat.
      cbn [value_at fst snd value_of_subkind block_of].
      destruct (lookup s (static_values statics)) as [allocated | ] eqn:Hl;
        [ | discriminate Hat ].
      destruct allocated as [ | | tag fields | | | | ]; try discriminate Hat.
      destruct (HS_block s tag fields Hl (Hsu Hhu))
        as (fields' & Hfound & Hfr).
      rewrite Hfound.
      apply (IH m (Node_symbol s) tag fields fields' Hm);
        [ | exact Hfr | exact Hat ].
      exact (Hmd (Node_symbol s) Hmay (HS_sourced s _ Hl)).
    + destruct (HR_block _ _ _ _ Hv)
        as (a & fields' & Hmay & Hhs & -> & Hfr).
      exact (IH m a tag fields fields' Hm (Hmd a Hmay Hhs) Hfr Hat).
  - (* No shape *)
    intros m a tag fields fields' _ _ _ Hat. discriminate Hat.
  - (* An undetermined shape *)
    intros tag' rest IH m a tag fields fields' Hm Hd Hfr Hat.
    cbn [rewrite_shapes block_of_shapes block_of_shapes] in Hat |- *.
    destruct (Z.eqb tag tag'); [ reflexivity | ].
    exact (IH m a tag fields fields' Hm Hd Hfr Hat).
  - (* A determined shape *)
    intros tag' sks IHsks rest IH m a tag fields fields' Hm Hd Hfr Hat.
    cbn [rewrite_shapes block_of_shapes block_of_shapes] in Hat |- *.
    destruct (Z.eqb tag tag').
    + exact (IHsks m a 0 fields fields' Hm Hd Hfr Hat).
    + exact (IH m a tag fields fields' Hm Hd Hfr Hat).
  - (* No field *)
    intros m a i fields fields' _ _ Hfr Hat.
    destruct fields as [ | field fields]; [ | discriminate Hat ].
    destruct fields' as [ | field' fields']; [ reflexivity | contradiction ].
  - (* A field *)
    intros nb sk IHsk rest IH m a i fields fields' Hm Hd Hfr Hat.
    destruct fields as [ | field fields]; [ discriminate Hat | ].
    destruct fields' as [ | field' fields']; [ contradiction | ].
    destruct Hfr as [Hfield Hfr].
    rewrite fields_of_subkinds_at in Hat.
    apply andb_true_iff in Hat as [Hat Hrest].
    apply andb_true_iff in Hat as [Hk Hat].
    cbn [rewrite_field_subkinds]. rewrite fields_of_subkinds_at.
    rewrite (IH m a (S i) fields fields' Hm Hd Hfr Hrest), andb_true_r.
    apply FlambdaPrimitiveProofs.kind_eqb_eq in Hk.
    destruct (Hfield Hk) as (from & Hcons & Hused & Hunused).
    assert (Hk' : kind_of_value field' = Value).
    { destruct (s_field_used sol a (Field_block i Value)).
      - rewrite (HR_kind _ _ _ (proj2 (Hused eq_refl))). exact Hk.
      - rewrite (Hunused eq_refl). reflexivity. }
    rewrite Hk', FlambdaPrimitiveProofs.kind_eqb_refl. cbn [andb].
    destruct (field_metadata m a from (Field_block i Value) Hm Hd Hcons
                (block_not_local i Value))
      as [Hun Hus].
    set (ps := rewrite_subkind ctx (follow_field ctx m (Field_block i Value))
                 nb sk).
    enough (Hps : value_at statics' ps field' = true)
      by (destruct ps; exact Hps).
    unfold ps.
    destruct (s_field_used sol a (Field_block i Value)) eqn:Hfu.
    + destruct (Hused eq_refl) as [Hhu Hv].
      destruct (erasing (follow_field ctx m (Field_block i Value))) eqn:He.
      * rewrite (rewrite_subkind_erasing _ nb sk He).
        exact (erase_sound nb sk field from field' Hv Hat).
      * destruct (Hus eq_refl) as [He' | Hmd]; [ congruence | ].
        exact (IHsk _ nb field from field' He Hmd Hhu Hv Hat).
    + rewrite (Hunused eq_refl), (Hun eq_refl),
        (rewrite_subkind_erasing At_least_one_source_no_usages nb sk eq_refl).
      apply FlambdaSubkindProofs.value_at_any_value.
Qed.

(* The statement, at the node of the name. *)
Lemma subkind_sound_at (x : node) (nb : bool) (sk : subkind) (v v' : value) :
  R v x v' -> value_at statics (nb, sk) v = true ->
  value_at statics'
    (rewrite_kind_with_subkind ctx x (nb, sk)) v'
  = true.
Proof.
  intros Hv Hat. unfold rewrite_kind_with_subkind. cbn [fst snd].
  destruct (metadata_for_name_at ctx x)
    as [Hmd Hhu].
  destruct (erasing (metadata_for_name ctx x)) eqn:He.
  - rewrite (rewrite_subkind_erasing _ nb sk He).
    exact (erase_sound nb sk v x v' Hv Hat).
  - apply (proj1 subkinds_sound_all sk _ nb v x v' He Hmd);
      [ | exact Hv | exact Hat ].
    destruct (forgets (metadata_for_name ctx x)) eqn:Hf;
      [ | exact (Hhu eq_refl) ].
    destruct (metadata_for_name ctx x) as [ | | | us | ] eqn:Hm;
      try discriminate He; try discriminate Hf.
    exact (metadata_usages_used x us Hm).
Qed.

End Subkinds_sound.

(* The relation [rebuilt_value]. *)
Section Subkinds_rebuilt.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.

Hypothesis Hc :
  closed is_local (graph_of_facts F) (solution_of_tables T).
Hypothesis Hlocal : is_local_slots_only is_local.

Local Abbreviation G := (graph_of_facts F).
Local Abbreviation sol := (solution_of_tables T).

Lemma rebuilt_null (v : value) (n : node) (v' : value) :
  rebuilt_value G sol v n v' -> v' = Value_const Null ->
  v = Value_const Null.
Proof.
  intros Hv Heq. subst v'.
  destruct v; cbn [rebuilt_value] in Hv; try contradiction.
  - destruct Hv as [_ Heq]. exact (eq_sym Heq).
  - destruct Hv as (sites & vs & Heq & _). discriminate Heq.
  - destruct Hv as [Heq _]. discriminate Heq.
  - destruct Hv as (a & fields' & _ & _ & Heq & _). discriminate Heq.
  - destruct Hv as (elements' & Heq). discriminate Heq.
  - destruct Hv as (a & bn & from & _ & _ & _ & _ & Heq).
    destruct (s_field_used sol a (Field_boxed_number bn)); discriminate Heq.
  - destruct Hv as (closure' & args' & Heq). discriminate Heq.
Qed.

Lemma rebuilt_const (c : const) (n : node) (v' : value) :
  rebuilt_value G sol (Value_const c) n v' -> v' = Value_const c.
Proof. intros [_ ->]. reflexivity. Qed.

(* What is kept at [Anything] and at [Tagged_immediate]. *)
(* Under a metadata of any usage, the rebuild makes poison of no value:
   the contents of a boxed number have a use. *)
Lemma any_usage_not_poison (v : value) (n : node) (v' : value)
    (k : flambda_kind) :
  metadata_at sol Many_sources_any_usage n -> rebuilt_value G sol v n v' ->
  v' = Value_const (Poison k) -> v = Value_const (Poison k).
Proof.
  intros Hmd Hv Heq0. subst v'.
  destruct v; cbn [rebuilt_value] in Hv; try contradiction.
  - destruct Hv as [_ Heq]. exact (eq_sym Heq).
  - destruct Hv as (sites & vs & Heq & _). discriminate Heq.
  - destruct Hv as [Heq _]. discriminate Heq.
  - destruct Hv as (a & fields' & _ & _ & Heq & _). discriminate Heq.
  - destruct Hv as (elements' & Heq). discriminate Heq.
  - destruct Hv as (a & bn & from & Hmay & Hhs & _ & Hcons & Heq).
    pose proof (Hmd a Hmay Hhs) as Hau. cbn [describes] in Hau.
    rewrite (field_used_any_usage _ _ _ (subkinds_closed is_local F T Hc)
               a _ from Hcons Hau (boxed_not_local is_local Hlocal bn))
      in Heq.
    discriminate Heq.
  - destruct Hv as (closure' & args' & Heq). discriminate Heq.
Qed.

Lemma field_rebuilt_R (a : node) (i : nat) (fields fields' : list value) :
  fields_rebuilt (field_rebuilt G sol (rebuilt_value G sol) a) i fields
    fields' ->
  fields_rebuilt (field_R F T (rebuilt_value G sol) a) i fields fields'.
Proof.
  revert i fields'.
  induction fields as [ | field fields IH]; intros i [ | field' fields'] Hf;
    cbn [fields_rebuilt] in Hf |- *; try contradiction; [ exact I | ].
  destruct Hf as [Hfield Hrest]. split; [ | exact (IH (S i) fields' Hrest) ].
  intros Hk. unfold field_rebuilt in Hfield. rewrite Hk in Hfield.
  exact Hfield.
Qed.

End Subkinds_rebuilt.

Theorem schedule_rewrite_kind_with_subkind_sound :
  schedule_rewrite_kind_with_subkind_sound_statement.
Proof.
  intros is_local F T sets statics statics' x [nb sk] v v' Hsched Hlocal
    Halloc Hst Hv Hat.
  pose proof (check_closed_sound is_local F T (proj2 Hsched)) as Hc.
  apply (subkind_sound_at is_local F T sets statics statics' Hc Hlocal
           (rebuilt_value (graph_of_facts F) (solution_of_tables T)))
    with (v := v);
    [ exact (rebuilt_value_kind (graph_of_facts F) (solution_of_tables T))
    | exact (rebuilt_null F T)
    | exact (rebuilt_const F T)
    | exact (any_usage_not_poison is_local F T Hc Hlocal)
    | intros s n v'' Hs; exact Hs
    | | | | | | exact Hv | exact Hat ].
  - intros tag fields n v'' (a & fields' & Hmay & Hhs & -> & Hfr).
    exists a, fields'.
    split; [ exact Hmay | split; [ exact Hhs | split; [ reflexivity | ] ] ].
    exact (field_rebuilt_R F T a 0 fields fields' Hfr).
  - intros c n v'' Hb. exact Hb.
  - intros s allocated Hl. exact (proj1 (Halloc s allocated Hl)).
  - intros s c Hl Hhu. exact (Hst s _ Hl Hhu).
  - intros s tag fields Hl Hhu.
    destruct (Hst s _ Hl Hhu) as (fields' & Hfound & Hfr).
    exists fields'. split; [ exact Hfound | ].
    exact (field_rebuilt_R F T _ 0 fields fields' Hfr).
Qed.

(* The relation of the simulation (RP.rel) and its static environments
   (RP.statics_rel) have of the values what the proof reads, so that the
   rebuild with types, which rewrites what the parameters kept state
   ([subkinds_of_context]), states only what holds of the values that
   the rebuild gives them (RP.types_sound). *)
Section Subkinds_rel.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Variable sets : list set_of_closures.

Hypothesis Hc :
  closed is_local (graph_of_facts F) (solution_of_tables T).
Hypothesis Hlocal : is_local_slots_only is_local.
Hypothesis Hexact :
  field_used_exact is_local (graph_of_facts F) (solution_of_tables T).

Local Abbreviation G := (graph_of_facts F).
Local Abbreviation sol := (solution_of_tables T).
Local Abbreviation ctx := (plain_context is_local F T sets).

Variable kept : value_slot -> bool.
Variable called : node -> code_id -> Prop.
Variables exact partials : Prop.
Variable located : location -> option node.
Variable β : location -> location -> Prop.
Variable sets_exact : Prop.

Local Abbreviation rel :=
  (RP.rel G sol kept called exact partials located β sets_exact).

Lemma rel_null (v : value) (n : node) (v' : value) :
  rel v n v' -> v' = Value_const Null -> v = Value_const Null.
Proof.
  intros Hv ->.
  destruct v; cbn [RP.rel] in Hv; try contradiction;
    repeat match goal with
           | H : ∃ _, _ |- _ => destruct H
           | H : _ ∧ _ |- _ => destruct H
           end;
    first
      [ congruence
      | match goal with
        | H : _ = (if ?b then _ else _) |- _ => destruct b; congruence
        end ].
Qed.

Lemma rel_poison (v : value) (n : node) (v' : value) (k : flambda_kind) :
  metadata_at sol Many_sources_any_usage n -> rel v n v' ->
  v' = Value_const (Poison k) -> v = Value_const (Poison k).
Proof.
  intros Hmd Hv ->.
  destruct v; cbn [RP.rel] in Hv; try contradiction.
  all: try solve
    [ repeat match goal with
             | H : ∃ _, _ |- _ => destruct H
             | H : _ ∧ _ |- _ => destruct H
             end;
      congruence ].
  destruct Hv as (a & bn & from & Hmay & Hhs & _ & Hcons & Heq).
  pose proof (Hmd a Hmay Hhs) as Hau. cbn [describes] in Hau.
  rewrite (field_used_any_usage _ _ _ (subkinds_closed is_local F T Hc)
             a _ from Hcons Hau (boxed_not_local is_local Hlocal bn))
    in Heq.
  discriminate Heq.
Qed.

(* The fields of a block related by the simulation, a field used having a
   use where it is held. *)
Lemma fields_rel_R (a : node) (i : nat) (fields fields' : list value) :
  RP.fields_related
    (fun i field field' =>
       ∃ from : node,
         g_constructor G a (Field_block i Value) from
         ∧ (s_field_used sol a (Field_block i Value) = true ->
            rel field from field')
         ∧ (s_field_used sol a (Field_block i Value) = false ->
            field' = Value_const (Poison Value)))
    i fields fields' ->
  fields_rebuilt (field_R F T rel a) i fields fields'.
Proof.
  revert i fields'.
  induction fields as [ | field fields IH]; intros i [ | field' fields'] Hf;
    cbn [RP.fields_related fields_rebuilt] in Hf |- *; try contradiction;
    [ exact I | ].
  destruct Hf as [(from & Hcons & Hused & Hunused) Hrest].
  split; [ | exact (IH (S i) fields' Hrest) ].
  intros _. exists from.
  split; [ exact Hcons | split; [ | exact Hunused ] ].
  intros Hu. split; [ | exact (Hused Hu) ].
  exact (used_field_hu is_local G sol (subkinds_closed is_local F T Hc)
           Hexact _ _ _ Hu Hcons).
Qed.

(* What a parameter of the rebuild with types states holds of the value
   that the rebuild gives it, related to one of the first run of what the
   parameter stated; nothing is stated of a parameter with no use. *)
Lemma subkinds_of_context_sound (statics statics' : static_env)
    (nd : node) (nb : bool) (sk : subkind) (v v' : value) :
  RP.statics_sourced sol statics ->
  (∀ (s : symbol) (c : const),
     lookup s (static_values statics)
     = Some (Static_boxed_number (Value_const c)) ->
     s_has_usage sol (Node_symbol s) = true ->
     lookup s (static_values statics')
     = Some (Static_boxed_number (Value_const c))) ->
  (∀ (s : symbol) (tag : Z) (fields : list value),
     lookup s (static_values statics) = Some (Static_block tag fields) ->
     s_has_usage sol (Node_symbol s) = true ->
     ∃ fields' : list value,
       lookup s (static_values statics') = Some (Static_block tag fields')
       ∧ fields_rebuilt (field_R F T rel (Node_symbol s)) 0 fields fields') ->
  (s_has_usage sol nd = true -> rel v nd v') ->
  value_at statics (nb, sk) v = true ->
  value_at statics' (rewrite_kind_with_subkind ctx nd (nb, sk)) v' = true.
Proof.
  intros Hsrc Hboxed Hblocks Hrel Hat.
  destruct (s_has_usage sol nd) eqn:Hhu.
  - apply (subkind_sound_at is_local F T sets statics statics' Hc Hlocal
             rel) with (v := v);
      [ intros v0 n v0' H; eapply RP.rel_kind; exact H
      | exact rel_null
      | intros c n v0' [_ ->]; reflexivity
      | exact rel_poison
      | intros s n v0' H; exact H
      | | intros c n v0' H; exact H
      | intros s allocated Hl; exact (proj1 (Hsrc s allocated Hl))
      | exact Hboxed | exact Hblocks | exact (Hrel eq_refl) | exact Hat ].
    intros tag fields n v0' (a & fields' & Hmay & -> & Hf & Hhs & _).
    exists a, fields'.
    split; [ exact Hmay | split; [ exact Hhs | split; [ reflexivity | ] ] ].
    exact (fields_rel_R a 0 fields fields' Hf).
  - unfold rewrite_kind_with_subkind. cbn [fst snd].
    rewrite (rewrite_subkind_erasing is_local F T sets); [ | ].
    + apply FlambdaSubkindProofs.value_at_any_value.
    + unfold metadata_for_name, get_usages.
      change (has_use ctx nd) with (s_has_usage sol nd).
      rewrite Hhu.
      destruct (get_single_source ctx nd); reflexivity.
Qed.

End Subkinds_rel.

(* The rebuild with types states only what holds, whatever the arguments
   of the relation of the simulation. *)
Lemma subkinds_of_context_sound_all (is_local : field -> bool) (F : facts)
    (T : tables) (sets : list set_of_closures)
    (code_deps : finite_map FlambdaReaperTraversal.code_dep) (e : expr) :
  closed is_local (graph_of_facts F) (solution_of_tables T) ->
  is_local_slots_only is_local ->
  field_used_exact is_local (graph_of_facts F) (solution_of_tables T) ->
  RP.types_sound_all (graph_of_facts F) (solution_of_tables T) F
    (subkinds_of_context (plain_context is_local F T sets) code_deps e).
Proof.
  intros Hc Hlocal Hexact cds keep hp b ids ff ex se cc cdeps cmds
    located.
  unfold RP.types_sound, subkinds_of_context. cbv beta iota.
  cbn [FlambdaReaperRebuild.st_rewrite]. unfold rewrite_of_context.
  intros n [nb sk] v v' statics statics' Hst Hsrc Hrel Hat.
  destruct Hst as (_ & Hblocks & Honly & _).
  eapply (subkinds_of_context_sound is_local F T sets Hc Hlocal Hexact);
    [ exact Hsrc | | | exact Hrel | exact Hat ].
  - intros s c Hl Hhu.
    destruct (Honly s _ Hl)
      as [(tag & fields & Heq) | [(slot & syms & decls & vs & Heq & _) | Ho]];
      try discriminate Heq.
    destruct Ho as [[Hn | (v0 & Hls' & Hv0)] Hbound];
      [ destruct (Hbound Hhu Hn) | ].
    rewrite Hls'. destruct Hv0 as [-> | Hsim]; [ reflexivity | ].
    cbn [RP.sim] in Hsim. rewrite Hsim. reflexivity.
  - intros s tag fields Hl Hhu.
    destruct (Hblocks s tag fields Hl Hhu) as (fields' & Hl' & Hf).
    exists fields'. split; [ exact Hl' | ].
    exact (fields_rel_R is_local F T Hc Hexact _ _ _ _ _ _ _ _ 0 fields
             fields' Hf).
Qed.

(* ======================================================================== *)
(* The reaper with types                                                    *)
(* ======================================================================== *)

Theorem schedule_with_types_refines_local :
  schedule_with_types_refines_local_statement.
Proof.
  intros flag is_local u e T sets b Hsched Hlocal Hfrag Hcf Hwf Hdist
    Hexits Hcheck Hlrs Hcheck_exact.
  exact (RP.rebuild_with_refines_local flag is_local u e T b _ Hlocal Hfrag
           Hcf Hwf Hexits Hcheck Hlrs Hcheck_exact
           (subkinds_of_context_sound_all is_local _ T sets _ _
              (check_closed_sound is_local _ _ Hcheck) Hlocal
              (check_field_used_exact_sound is_local _ _ Hcheck_exact))
           (subkinds_of_context_deps _ _ _)
           (subkinds_of_context_conts _ _ _ Hdist)).
Qed.

Theorem schedule_with_types_refines_up_to_heap_local :
  schedule_with_types_refines_up_to_heap_local_statement.
Proof.
  intros flag is_local u e T sets b Hsched Hlocal Hfrag Hdc Hrk Hwf Hdist
    Hexits Hcheck Hlrs Hcheck_exact.
  exact (RP.rebuild_with_refines_up_to_heap_local flag is_local u e T b _
           Hlocal Hfrag Hdc Hrk Hwf Hexits Hcheck Hlrs Hcheck_exact
           (subkinds_of_context_sound_all is_local _ T sets _ _
              (check_closed_sound is_local _ _ Hcheck) Hlocal
              (check_field_used_exact_sound is_local _ _ Hcheck_exact))
           (subkinds_of_context_deps _ _ _)
           (subkinds_of_context_conts _ _ _ Hdist)).
Qed.

Theorem schedule_cc_with_types_refines_up_to_heap_local :
  schedule_cc_with_types_refines_up_to_heap_local_statement.
Proof.
  intros flag is_local u e T sets cannot_change b Hsched Hlocal Hfrag Hdc Hrk
    Hwf Hdist Hexits Hcheck Hlrs Hcheck_exact Hccc Hwid.
  pose proof (CCP.traverse_witness_code_ids flag u e) as Hcid.
  assert (Hkinded : RP.calls_kinded [] e = true).
  { apply (proj1 RP.calls_kinded_of_results e [] [] [] Hrk).
    intros k l Hl. discriminate Hl. }
  destruct (CCP.check_cc_closed_sound _ _ _ Hccc) as (ccw & Hcl).
  exact (RP.exits_rel_heap _ false _ _
           (RP.rebuild_cc_with_refines_checked_local true false flag is_local
              u e T (fun n => mem_node n cannot_change) ccw b _ Hlocal Hfrag
              (proj1 (RP.any_kind_arguments_checked
                        (FlambdaReaperFlowSpec.unit_codes e)) e Hdc)
              Hkinded Hwf Hexits Hcheck Hlrs Hcheck_exact
              (subkinds_of_context_sound_all is_local _ T sets _ _
                 (check_closed_sound is_local _ _ Hcheck) Hlocal
                 (check_field_used_exact_sound is_local _ _ Hcheck_exact))
              (subkinds_of_context_deps _ _ _)
              (subkinds_of_context_conts _ _ _ Hdist) Hrk Hcl
              (CCP.check_apply_widgets_sound _ _ Hwid)
              (CCP.check_witness_code_ids_sound _ Hcid))).
Qed.

(* The rebuild with types refines the unit up to observation, as the
   rebuild without types does
   (FlambdaReaperRebuildProofs.rebuild_refines_observably_local). *)
Lemma schedule_with_types_refines_observably_local
    (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (sets : list set_of_closures) (b : bool) :
  schedule_solution is_local (traverse_unit flag u e) T ->
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
  FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
  well_formed_unit u e = true ->
  distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
  FlambdaReaperRebuildSpec.exits_one_value u e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  check_local_reads_used is_local (traverse_unit flag u e) T = true ->
  check_field_used_exact is_local (traverse_unit flag u e) T = true ->
  FlambdaReaperRebuildSpec.program_refines_observably e
    (rebuild_unit_with_types_from_tables is_local (traverse_unit flag u e) T
       sets (FlambdaReaperCallingConventions.unit_code_deps flag u e) b e).
Proof.
  intros Hsched Hlocal Hfrag Hdc Hrk Hwf Hdist Hexits Hcheck Hlrs
    Hcheck_exact.
  assert (Hkinded : RP.calls_kinded [] e = true).
  { apply (proj1 RP.calls_kinded_of_results e [] [] [] Hrk).
    intros k l Hl. discriminate Hl. }
  exact (proj1 (RP.exits_rel_flow false _ _
                  (RP.rebuild_with_refines_checked_local false false flag
                     is_local u e T b _ Hlocal Hfrag
                     (proj1 (RP.any_kind_arguments_checked
                               (FlambdaReaperFlowSpec.unit_codes e)) e Hdc)
                     Hkinded Hwf Hexits Hcheck Hlrs Hcheck_exact
                     (subkinds_of_context_sound_all is_local _ T sets _ _
                        (check_closed_sound is_local _ _ Hcheck) Hlocal
                        (check_field_used_exact_sound is_local _ _
                           Hcheck_exact))
                     (subkinds_of_context_deps _ _ _)
                     (subkinds_of_context_conts _ _ _ Hdist)
                     (fun _ => Hrk)))).
Qed.

Theorem schedule_unbox_with_types_refines_observably_local :
  schedule_unbox_with_types_refines_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b Hsched
    Hlocal_slots Hfragment Hstatic Hkinded Hwell_formed Hdist Hone Hclosed
    Hlrs Hexact Hlocal Hcheck.
  apply (URP.refines_observably_refines _
           (State (rebuild_unit_with_types_from_tables is_local
                     (traverse_unit flag u e) T []
                     (FlambdaReaperCallingConventions.unit_code_deps flag u
                        e)
                     b e)
              [] [] empty_static_env empty_heap no_reads)).
  - exact (schedule_with_types_refines_observably_local flag is_local u e T []
             b Hsched Hlocal_slots Hfragment
             (RP.static_constants_any_kind_arguments _ e Hstatic)
             Hkinded Hwell_formed Hdist Hone Hclosed Hlrs Hexact).
  - exact (rebuild_unbox_with_types_refines_rebuild flag is_local u e T
             cannot_change
             (FlambdaReaperCallingConventions.unit_code_deps flag u e)
             dominated to_unbox b Hlocal_slots Hfragment Hclosed Hlocal
             Hcheck).
Qed.

Theorem schedule_unbox_with_types_refines_observably :
  schedule_unbox_with_types_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b Hsched
    Hlocal_slots Hprojections Hfragment Hstatic Hkinded Hwell_formed Hdist
    Hone Hclosed Hexact Hlocal Hcheck.
  exact (schedule_unbox_with_types_refines_observably_local flag is_local u e
           T cannot_change dominated to_unbox b Hsched Hlocal_slots
           Hfragment Hstatic Hkinded Hwell_formed Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hlocal_slots Hprojections)
           Hexact Hlocal Hcheck).
Qed.

Theorem schedule_unbox_with_types_refines_up_to_heap_local :
  schedule_unbox_with_types_refines_up_to_heap_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b Hsched
    Hlocal_slots Hfragment Hstatic Hkinded Hwell_formed Hdist Hone Hclosed
    Hlrs Hexact Hlocal Hcheck.
  apply (URHP.refines_up_to_heap_refines _
           (State (rebuild_unit_with_types_from_tables is_local
                     (traverse_unit flag u e) T []
                     (FlambdaReaperCallingConventions.unit_code_deps flag u
                        e)
                     b e)
              [] [] empty_static_env empty_heap no_reads)).
  - exact (schedule_with_types_refines_up_to_heap_local flag is_local u e T []
             b Hsched Hlocal_slots Hfragment
             (RP.static_constants_any_kind_arguments _ e Hstatic)
             Hkinded Hwell_formed Hdist Hone Hclosed Hlrs Hexact).
  - exact (rebuild_unbox_with_types_refines_rebuild_heap flag is_local u e T
             cannot_change
             (FlambdaReaperCallingConventions.unit_code_deps flag u e)
             dominated to_unbox b Hlocal_slots Hfragment Hclosed Hlocal
             Hcheck).
Qed.

Theorem schedule_unbox_with_types_refines_up_to_heap :
  schedule_unbox_with_types_refines_up_to_heap_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b Hsched
    Hlocal_slots Hprojections Hfragment Hstatic Hkinded Hwell_formed Hdist
    Hone Hclosed Hexact Hlocal Hcheck.
  exact (schedule_unbox_with_types_refines_up_to_heap_local flag is_local u e
           T cannot_change dominated to_unbox b Hsched Hlocal_slots
           Hfragment Hstatic Hkinded Hwell_formed Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hlocal_slots Hprojections)
           Hexact Hlocal Hcheck).
Qed.

(* The rebuild with types and changes of calling convention refines the
   unit up to observation, as the rebuild without types does
   (FlambdaReaperCallingConventionsProofs.rebuild_cc_refines_observably_local).
   *)
Lemma schedule_cc_with_types_refines_observably_local
    (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (sets : list set_of_closures) (cannot_change : list node) (b : bool) :
  schedule_solution is_local (traverse_unit flag u e) T ->
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
  FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
  well_formed_unit u e = true ->
  distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
  FlambdaReaperRebuildSpec.exits_one_value u e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  check_local_reads_used is_local (traverse_unit flag u e) T = true ->
  check_field_used_exact is_local (traverse_unit flag u e) T = true ->
  FlambdaReaperCallingConventions.check_cc_closed (traverse_unit flag u e) T
    cannot_change
  = true ->
  FlambdaReaperCallingConventionsSpec.check_apply_widgets
    (traverse_unit flag u e) T
  = true ->
  FlambdaReaperRebuildSpec.program_refines_observably e
    (rebuild_unit_cc_with_types_from_tables is_local (traverse_unit flag u e)
       T sets cannot_change
       (FlambdaReaperCallingConventions.unit_code_deps flag u e) b e).
Proof.
  intros Hsched Hlocal Hfrag Hdc Hrk Hwf Hdist Hexits Hcheck Hlrs
    Hcheck_exact Hccc Hwid.
  pose proof (CCP.traverse_witness_code_ids flag u e) as Hcid.
  assert (Hkinded : RP.calls_kinded [] e = true).
  { apply (proj1 RP.calls_kinded_of_results e [] [] [] Hrk).
    intros k l Hl. discriminate Hl. }
  destruct (CCP.check_cc_closed_sound _ _ _ Hccc) as (ccw & Hcl).
  exact (proj1 (RP.exits_rel_flow false _ _
                  (RP.rebuild_cc_with_refines_checked_local false false flag
                     is_local u e T (fun n => mem_node n cannot_change) ccw b
                     _ Hlocal Hfrag
                     (proj1 (RP.any_kind_arguments_checked
                               (FlambdaReaperFlowSpec.unit_codes e)) e Hdc)
                     Hkinded Hwf Hexits Hcheck Hlrs Hcheck_exact
                     (subkinds_of_context_sound_all is_local _ T sets _ _
                        (check_closed_sound is_local _ _ Hcheck) Hlocal
                        (check_field_used_exact_sound is_local _ _
                           Hcheck_exact))
                     (subkinds_of_context_deps _ _ _)
                     (subkinds_of_context_conts _ _ _ Hdist) Hrk Hcl
                     (CCP.check_apply_widgets_sound _ _ Hwid)
                     (CCP.check_witness_code_ids_sound _ Hcid)))).
Qed.

Theorem schedule_unbox_fixed_with_types_local_nr :
  schedule_unbox_fixed_with_types_local_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b nr Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hcalls
    Hcheck.
  exact (URP.refines_observably_refines _ _ _
           (schedule_cc_with_types_refines_observably_local flag is_local u e
              T [] cannot_change b Hsched Hslots Hfrag Hany Hrk Hwf Hdist
              Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_unbox_fixed_with_types_refines_cc_nr flag
              is_local u e T cannot_change dominated to_unbox b nr Hslots
              Hfrag Hdist Hclosed Hcalls Hcheck)).
Qed.

Theorem schedule_unbox_fixed_with_types_observably_nr :
  schedule_unbox_fixed_with_types_observably_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b nr Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hcalls Hcheck.
  exact (schedule_unbox_fixed_with_types_local_nr flag is_local u e
           T cannot_change dominated to_unbox b nr Hsched Hslots Hfrag Hany
           Hrk Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hcalls Hcheck).
Qed.

Theorem schedule_repr_fixed_with_types_local_nr :
  schedule_repr_fixed_with_types_local_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox tcr b nr Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hrepr
    Hcheck.
  exact (URP.refines_observably_refines _ _ _
           (schedule_cc_with_types_refines_observably_local flag is_local u e
              T [] cannot_change b Hsched Hslots Hfrag Hany Hrk Hwf Hdist
              Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_repr_fixed_with_types_refines_cc_nr flag is_local u e T
              cannot_change dominated to_unbox tcr b nr Hslots Hfrag Hclosed
              Hrepr Hcheck)).
Qed.

Theorem schedule_repr_fixed_with_types_observably_nr :
  schedule_repr_fixed_with_types_observably_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox tcr b nr Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hrepr Hcheck.
  exact (schedule_repr_fixed_with_types_local_nr flag is_local u e T
           cannot_change dominated to_unbox tcr b nr Hsched Hslots Hfrag Hany
           Hrk Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hrepr Hcheck).
Qed.

Theorem schedule_unbox_nr_ind_with_types_local :
  schedule_unbox_nr_ind_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b nr Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hcalls Hcheck.
  exact (URP.refines_observably_refines _ _ _
           (schedule_cc_with_types_refines_observably_local flag is_local u e
              T [] cannot_change b Hsched Hslots Hfrag Hany Hrk Hwf Hdist
              Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_unbox_nr_ind_with_types_refines_cc flag is_local u e T T1
              cannot_change dominated to_unbox b nr Hslots Hfrag Hdist Hclosed
              Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck)).
Qed.

Theorem schedule_unbox_nr_ind_with_types_observably :
  schedule_unbox_nr_ind_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b nr Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck.
  exact (schedule_unbox_nr_ind_with_types_local flag is_local u e T T1
           cannot_change dominated to_unbox b nr Hsched Hslots Hfrag Hany Hrk
           Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck).
Qed.

Theorem schedule_unbox_unit_never_with_types_local :
  schedule_unbox_unit_never_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hcalls Hcov Hcheck.
  exact (schedule_unbox_nr_ind_with_types_local flag is_local u e T T1
           cannot_change dominated to_unbox b _ Hsched Hslots Hfrag Hany Hrk
           Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1
           (URUF.unit_never_covered _ _ _ _ _ _ _ _ _ e Hcalls Hcov) Hcheck).
Qed.

Theorem schedule_unbox_unit_never_with_types_observably :
  schedule_unbox_unit_never_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hcalls Hcov Hcheck.
  exact (schedule_unbox_nr_ind_with_types_observably flag is_local u e T T1
           cannot_change dominated to_unbox b _ Hsched Hslots Hproj Hfrag Hany
           Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1
           (URUF.unit_never_covered _ _ _ _ _ _ _ _ _ e Hcalls Hcov) Hcheck).
Qed.
